'''Tests for canonizers'''
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from functools import partial

import pytest
import torch
from torch.nn import Sequential
from helpers import assert_identity_hook

from zennit.canonizers import Canonizer, CompositeCanonizer
from zennit.canonizers import SequentialMergeBatchNorm, NamedMergeBatchNorm, AttributeCanonizer
from zennit.core import Composite, ParamMod, RemovableHandleList
from zennit.types import BatchNorm


def test_merge_batchnorm_consistency(module_linear, module_batchnorm, data_linear):
    '''Test whether the output of the merged batchnorm is consistent with its original output.'''
    output_linear_before = module_linear(data_linear)
    output_batchnorm_before = module_batchnorm(output_linear_before)
    canonizer = SequentialMergeBatchNorm()

    try:
        canonizer.register((module_linear,), module_batchnorm)
        output_linear_canonizer = module_linear(data_linear)
        output_batchnorm_canonizer = module_batchnorm(output_linear_canonizer)
    finally:
        canonizer.remove()

    output_linear_after = module_linear(data_linear)
    output_batchnorm_after = module_batchnorm(output_linear_after)

    assert all(torch.allclose(left, right, atol=1e-5) for left, right in [
        (output_linear_before, output_linear_after),
        (output_batchnorm_before, output_batchnorm_after),
        (output_batchnorm_before, output_linear_canonizer),
        (output_linear_canonizer, output_batchnorm_canonizer),
    ])


@pytest.mark.parametrize('canonizer_fn', [
    SequentialMergeBatchNorm,
    partial(NamedMergeBatchNorm, [(['dense0'], 'bnorm0')]),
])
def test_merge_batchnorm_apply(canonizer_fn, module_linear, module_batchnorm, data_linear):
    '''Test whether SequentialMergeBatchNorm merges BatchNorm modules correctly and keeps the output unchanged.'''
    model = Sequential(OrderedDict([
        ('dense0', module_linear),
        ('bnorm0', module_batchnorm)
    ]))
    output_before = model(data_linear)

    handles = RemovableHandleList(
        module.register_forward_hook(assert_identity_hook(True, 'BatchNorm was not merged!'))
        for module in model.modules() if isinstance(module, BatchNorm)
    )

    canonizer = canonizer_fn()

    canonizer_handles = RemovableHandleList(canonizer.apply(model))
    try:
        output_canonizer = model(data_linear)
    finally:
        handles.remove()
        canonizer_handles.remove()

    handles = RemovableHandleList(
        module.register_forward_hook(assert_identity_hook(False, 'BatchNorm was not restored!'))
        for module in model.modules() if isinstance(module, BatchNorm)
    )

    try:
        output_after = model(data_linear)
    finally:
        handles.remove()

    assert torch.allclose(output_canonizer, output_before, rtol=1e-5), 'Canonizer changed output after register!'
    assert torch.allclose(output_before, output_after, rtol=1e-5), 'Canonizer changed output after remove!'


@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize('raise_error', [False, True])
def test_merge_batchnorm_restores_registered_state(bias, raise_error):
    '''Restore parameters used by optimizers and state_dict after ParamMod, including exceptional exits.'''
    model = Sequential(
        torch.nn.Conv2d(2, 2, 1, bias=bias, dtype=torch.float64),
        torch.nn.BatchNorm2d(2, dtype=torch.float64),
    ).eval()
    with torch.no_grad():
        model[0].weight.fill_(0.2)
        if bias:
            model[0].bias.fill_(0.1)
        model[1].weight.copy_(torch.tensor([1.5, 0.7]))
        model[1].bias.copy_(torch.tensor([-0.2, 0.3]))
        model[1].running_mean.copy_(torch.tensor([0.1, -0.4]))
        model[1].running_var.copy_(torch.tensor([0.8, 1.4]))
    reference = deepcopy(model)
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    state = {name: value.clone() for name, value in model.state_dict().items()}
    data = torch.arange(36, dtype=torch.float64).reshape(2, 2, 3, 3) / 10
    expected_error = pytest.raises(RuntimeError, match='test exit') if raise_error else nullcontext()

    with expected_error, Composite(canonizers=[SequentialMergeBatchNorm()]).context(model):
        with ParamMod(lambda value, _: value * 2)(model[0]):
            if raise_error:
                raise RuntimeError('test exit')

    restored_parameters = dict(model.named_parameters())
    assert restored_parameters.keys() == parameters.keys()
    assert all(restored_parameters[name] is value for name, value in parameters.items())
    assert all(dict(model.named_buffers())[name] is value for name, value in buffers.items())
    torch.testing.assert_close(model.state_dict(), state)
    torch.testing.assert_close(model(data), reference(data))

    for current in (model, reference):
        optimizer = torch.optim.SGD(current.parameters(), lr=0.1)
        current(data).square().sum().backward()
        optimizer.step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict())


def test_merge_batchnorm_restores_enclosing_tensor_overrides():
    '''Keep Tensor overrides and gradients from an enclosing canonizer when an inner one is removed.'''
    model = Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2)).double().eval()
    data = torch.ones(2, 2, dtype=torch.float64)
    parameters = tuple(model.parameters())
    expected_gradients = torch.autograd.grad(model(data).sum(), parameters)
    outer = SequentialMergeBatchNorm()
    inner = SequentialMergeBatchNorm()
    outer.register((model[0],), model[1])
    outer_weight = model[0].weight
    try:
        inner.register((model[0],), model[1])
        inner.remove()
        assert model[0].weight is outer_weight
        torch.testing.assert_close(torch.autograd.grad(model(data).sum(), parameters), expected_gradients)
    finally:
        outer.remove()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('nested', [False, True])
def test_merge_batchnorm_restores_registered_buffers(dtype, nested):
    '''Keep registered buffers visible after normal or nested removal and repeated dtype conversions.'''
    model = Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2)).to(dtype).eval()
    reference = deepcopy(model)
    outer = SequentialMergeBatchNorm()
    outer.register((model[0],), model[1])
    try:
        if nested:
            outer_mean = model[1].running_mean
            inner = SequentialMergeBatchNorm()
            inner.register((model[0],), model[1])
            inner.remove()
            assert model[1].running_mean is outer_mean
    finally:
        outer.remove()

    methods = ('double', 'float', 'double') if dtype == torch.float32 else ('float', 'double', 'float')
    for method in methods:
        getattr(model, method)()
        getattr(reference, method)()
        assert all(getattr(model[1], name) is value for name, value in model[1].named_buffers())
        data = torch.ones(2, 2, dtype=model[0].weight.dtype)
        torch.testing.assert_close(model(data), reference(data))


def test_attribute_canonizer(module_linear, data_linear):
    '''Test whether AttributeCanonizer overwrites and restores a linear module's forward correctly. '''
    model = Sequential(OrderedDict([
        ('dense0', module_linear),
    ]))
    output_before = model(data_linear)

    modules = [module_linear]
    module_type = type(module_linear)

    assert all(
        module.forward == module_type.forward.__get__(module) for module in modules
    ), 'Model has its forward already overwritten!'

    def attribute_map(name, module):
        if module is module_linear:
            return {'forward': lambda x: module_type.forward.__get__(module)(x) * 2}
        return None

    canonizer = AttributeCanonizer(attribute_map)

    handles = RemovableHandleList(canonizer.apply(model))
    try:
        assert not any(
            module.forward == module_type.forward.__get__(module) for module in modules
        ), 'Model forward was not overwritten!'
        output_canonizer = model(data_linear)
    finally:
        handles.remove()

    output_after = model(data_linear)

    assert all(
        module.forward == module_type.forward.__get__(module) for module in modules
    ), 'Model forward was not restored!'
    assert torch.allclose(output_canonizer, output_before * 2, rtol=1e-5), 'Canonizer output mismatch after register!'
    assert torch.allclose(output_before, output_after, rtol=1e-5), 'Canonizer changed output after remove!'


def test_composite_canonizer():
    '''Test whether CompositeCanonizer correctly combines two AttributeCanonizer canonizers.'''
    module_vanilla = torch.nn.Module()
    model = torch.nn.Sequential(module_vanilla)

    canonizer = CompositeCanonizer([
        AttributeCanonizer(lambda name, module: {'_test_x': 13}),
        AttributeCanonizer(lambda name, module: {'_test_y': 13}),
    ])

    handles = RemovableHandleList(canonizer.apply(model))
    try:
        assert hasattr(module_vanilla, '_test_x'), 'Model attribute _test_x was not overwritten!'
        assert hasattr(module_vanilla, '_test_y'), 'Model attribute _test_y was not overwritten!'
    finally:
        handles.remove()

    assert not hasattr(module_vanilla, '_test_x'), 'Model attribute _test_x was not removed!'
    assert not hasattr(module_vanilla, '_test_y'), 'Model attribute _test_y was not removed!'


def test_base_canonizer_cooperative_apply():
    '''Test whether Canonizer's apply method is cooperative.'''

    class DummyCanonizer(Canonizer):
        '''Class to test Canonizer's cooperative apply.'''
        def apply(self, root_module):
            '''Cooperative apply which appends a string 'dummy' to the result of the parent class.'''
            instances = super().apply(root_module)
            instances += ['dummy']
            return instances

        def register(self):
            '''No-op register for abstract method.'''

        def remove(self):
            '''No-op remove for abstract method.'''

    canonizer = DummyCanonizer()
    model = Sequential()
    instances = canonizer.apply(model)
    assert 'dummy' in instances, 'Unexpected canonizer instance list!'
