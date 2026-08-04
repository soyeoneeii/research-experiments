import glob
import re
import warnings
from abc import ABC, abstractmethod
from functools import reduce
from os.path import join
from typing import (Any, Callable, Iterable, Iterator, List, Optional, Tuple, Type, Union, cast,)

import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm



class DataInfluence(ABC):
    def __init__(self, model: Module, train_dataset: Dataset, **kwargs: Any) -> None:
        self.model = model
        self.train_dataset = train_dataset

    @abstractmethod
    def influence(self, inputs: Any = None, **kwargs: Any) -> Any:
        pass

    @classmethod
    def get_name(cls: Type["DataInfluence"]) -> str:
        return cls.__name__


def _load_flexible_state_dict(model: Module, path: str) -> float:
    """
    체크포인트 파일을 모델에 로드하고, 그 시점의 learning rate를 반환하는 함수
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True,)
    model.load_state_dict(checkpoint["model_state_dict"])
    return float(checkpoint.get("learning_rate", 1.0))


class TracInCPBase(DataInfluence):
    def __init__(
        self, model: Module, train_dataset: Union[Dataset, DataLoader],
        checkpoints: Union[str, List[str], Iterator[str]],
        checkpoints_load_func: Callable[[Module, str], float] = _load_flexible_state_dict,
        loss_fn: Optional[Union[Module, Callable]] = None, batch_size: Union[int, None] = 1,
        test_loss_fn: Optional[Union[Module, Callable]] = None,) -> None:
        
        self.model: Module = model
        self.checkpoints = checkpoints
        self._checkpoints: List[str] = self.checkpoints
        self.checkpoints_load_func = checkpoints_load_func
        self.loss_fn = loss_fn
        self.test_loss_fn = loss_fn if test_loss_fn is None else test_loss_fn
        self.batch_size = batch_size

        if not isinstance(train_dataset, DataLoader):
            assert isinstance(batch_size, int), (
                "since the `train_dataset` argument was a `Dataset`, "
                "`batch_size` must be an int.")
            self.train_dataloader = DataLoader(train_dataset, batch_size, shuffle=False)
        else:
            self.train_dataloader = train_dataset

        self.train_dataloader_len: Optional[int] = None
        try:
            self.train_dataloader_len = len(self.train_dataloader)
        except TypeError:
            warnings.warn(
                "Unable to determine the number of batches in training dataset "
                "`train_dataset`. Therefore, if showing the progress of computations, "
                "only the number of batches processed can be displayed, and not the "
                "percentage completion of the computation, nor any time estimates.",
                stacklevel=1,)


    @property
    def checkpoints(self) -> List[str]:
        return self._checkpoints


    @checkpoints.setter
    def checkpoints(self, checkpoints: Union[str, List[str], Iterator[str]]) -> None:
        if isinstance(checkpoints, str):
            self._checkpoints = sort_files(glob.glob(join(checkpoints, "*")))
        elif isinstance(checkpoints, List) and isinstance(checkpoints[0], str):
            self._checkpoints = sort_files(checkpoints)
        else:
            self._checkpoints = list(checkpoints)

        if len(self._checkpoints) <= 0:
            raise ValueError(f"Invalid checkpoints provided for TracIn class: {checkpoints}!")


    @abstractmethod
    def _influence(self, inputs: Union[Tuple[Any, ...], DataLoader], show_progress: bool = False,) -> Tensor:
        pass


    @abstractmethod
    def influence(self, inputs: Union[Tuple[Any, ...], DataLoader], show_progress: bool = False,):
        pass


    @classmethod
    def get_name(cls: Type["TracInCPBase"]) -> str:
        return cls.__name__


class TracInCPFast(TracInCPBase):
    def __init__(
        self, model: Module, final_fc_layer: Union[Module, str], train_dataset: Union[Dataset, DataLoader],
        checkpoints: Union[str, List[str], Iterator], checkpoints_load_func: Callable = _load_flexible_state_dict,
        loss_fn: Optional[Union[Module, Callable]] = None, batch_size: Union[int, None] = 1,
        test_loss_fn: Optional[Union[Module, Callable]] = None, vectorize: bool = False,) -> None:
        
        TracInCPBase.__init__(
            self, model, train_dataset,
            checkpoints, checkpoints_load_func,
            loss_fn, batch_size, test_loss_fn,)

        self.vectorize = vectorize
        self.final_fc_layer = cast(Module, final_fc_layer)
        for param in self.final_fc_layer.parameters():
            param.requires_grad = True

        assert loss_fn is not None, "loss function must not be none"

        self.reduction_type = _check_loss_fn(loss_fn, "loss_fn")
        self.test_reduction_type = (
            self.reduction_type
            if test_loss_fn is None
            else _check_loss_fn(test_loss_fn, "test_loss_fn")
        )


    @property
    def final_fc_layer(self) -> Module:
        return self._final_fc_layer


    @final_fc_layer.setter
    def final_fc_layer(self, layer: Union[Module, str]) -> None:
        if isinstance(layer, str):
            try:
                self._final_fc_layer = _get_module_from_name(self.model, layer)
                if not isinstance(self._final_fc_layer, Module):
                    raise Exception("No module found for final_fc_layer")
            except Exception as ex:
                raise ValueError(f'Invalid final_fc_layer str: "{layer}" provided!') from ex
        else:
            self._final_fc_layer = layer


    def influence(self, inputs: Tuple[Any, ...], show_progress: bool = False,) -> Tensor:
        """
        train_dataloader를 직접 순회하여 계산한다.
        따라서, 중앙에 학습데이터가 모두 존재할 때 사용할 수 있다.
        """
        assert inputs is not None, ("`inputs` argument is required.")
        return self._influence(inputs, show_progress=show_progress)


    def _influence(self,inputs: Tuple[Any, ...],show_progress: bool = False,) -> Tensor:
        train_dataloader = self.train_dataloader
        train_dataloader_iterable: Union[DataLoader, Iterable[Tuple[object, ...]]] = (train_dataloader)
    
        if show_progress:
            train_dataloader_iterable = progress(
                cast(Iterable[Tuple[object, ...]], train_dataloader),
                desc=(
                    f"Using {self.get_name()} to compute "
                    "influence for training batches"),
                total=self.train_dataloader_len,
            )
    
        return torch.cat(
            [
                self._influence_batch_tracincp_fast(inputs, batch)
                for batch in train_dataloader_iterable
            ],
            dim=1,
        )


    def _influence_batch_tracincp_fast(self, test_batch: Tuple[Any, ...], train_batch: Tuple[Any, ...],) -> Tensor:
        """
        test batch와 train batch 사이의 TracIn 점수를 계산하는 데 rank-1 분해로 효율적으로 계산한다.

        체크포인트 하나 당:
            1. 체크포인트 load 후 learning rate 가져온다.
            2. _basic_computation_tracincp_fast()로 test batch와 train batch의 input과 jacobian을 계산한다.
            3. TracIn 점수 = (learning rate) * (input끼리 내적값) * (jacobian끼리 내적값)
        모든 체크포인트에 대해서 반복하여 점수를 누적한다.

        return:
            (test_batch, train_batch) 크기의 점수 행렬. [i][j]는 test i에 대한 train j의 TracIn 점수임.
        """
        checkpoint = self.checkpoints[0]
        assert checkpoint is not None, "None returned from `checkpoints`, cannot load."

        learning_rate = self.checkpoints_load_func(self.model, checkpoint)
        
        batch_tracin_scores = self._get_checkpoint_contribution(test_batch=test_batch, train_batch=train_batch, learning_rate=learning_rate,)
        for checkpoint in self.checkpoints[1:]:
            assert checkpoint is not None, ("None returned from `checkpoints`, cannot load.")
            learning_rate = self.checkpoints_load_func(self.model, checkpoint,)
            batch_tracin_scores += self._get_checkpoint_contribution(test_batch=test_batch, train_batch=train_batch, learning_rate=learning_rate,)

        return batch_tracin_scores


    def _get_checkpoint_contribution(self, test_batch: Tuple[Any, ...], train_batch: Tuple[Any, ...], learning_rate: float,
                                    test_forward_fn: Optional[Callable] = None,
                                    train_forward_fn: Optional[Callable] = None,) -> Tensor:
        """
        현재 checkpoint에서 test_batch와 train_batch 사이의 TracIn 점수를 계산하는 함수
        중앙집중식에서 사용 가능
        """
        input_jacobians, input_layer_inputs = _basic_computation_tracincp_fast(
            self,
            test_batch[0:-1],
            test_batch[-1],
            self.test_loss_fn,
            self.test_reduction_type,
            forward_fn=test_forward_fn,
        )
    
        src_jacobian, src_layer_input = _basic_computation_tracincp_fast(
            self,
            train_batch[0:-1],
            train_batch[-1],
            self.loss_fn,
            self.reduction_type,
            forward_fn=train_forward_fn,
        )
        return (
            _tensor_batch_dot(input_jacobians, src_jacobian)
            * _tensor_batch_dot(input_layer_inputs, src_layer_input)
            * learning_rate
        )


    def compute_factors(self, batch: Tuple[Any, ...], loss_fn: Optional[Union[Module, Callable]],
                       reduction_type: str, forward_fn: Optional[Callable] = None,
                       ) -> Tuple[Tensor, Tensor]:
        return _basic_computation_tracincp_fast(
            self,
            batch[0:-1],
            batch[-1],
            loss_fn,
            reduction_type,
            forward_fn=forward_fn,
        )

    def compute_checkpoint_scores(self, test_jacobians: Tensor, test_layer_inputs: Tensor,
                                train_jacobians: Tensor, train_layer_inputs: Tensor, learning_rate: float,
                                )-> Tensor:
        """
        현재 체크포인트에서 test batch와 train batch 사이의 TracIn 점수를 행렬을 계산하는 함수
        return:
            [test_batch_size, train_batch_size] 크기의 TracIn 점수 행렬
        """
        return (
            _tensor_batch_dot(test_jacobians, train_jacobians)
            * _tensor_batch_dot(test_layer_inputs, train_layer_inputs)
            * learning_rate
        )



def _basic_computation_tracincp_fast(
    influence_instance: TracInCPFast,
    inputs: Tuple[Any, ...],
    targets: Tensor,
    loss_fn: Optional[Union[Module, Callable]] = None,
    reduction_type: Optional[str] = None,
    forward_fn: Optional[Callable[..., Tensor]] = None
) -> Tuple[Tensor, Tensor]:
    """
    forward hook으로 마지막 fc layer의 input을 가져오고, loss를 fc layer의 output에 대해 미분해 jacobian을 구한다.
    return:
        input_jacobians: 마지막 fc layer 출력에 대한 loss의 jacobians. (batch_size, output_dim)
        layer_inputs: 마지막 fc layer로 들어간 입력. (batch_size, input_dim)
    """
    layer_inputs: Optional[Tensor] = None

    def _capture_inputs(layer, input, output) -> None:
        nonlocal layer_inputs
        layer_inputs = input[0].detach() if isinstance(input, tuple) else input.detach()

    handle = influence_instance.final_fc_layer.register_forward_hook(_capture_inputs)
    try:
        if forward_fn is None:
            out = influence_instance.model(*inputs)
        else:
            out = forward_fn(*inputs)
    finally:
        handle.remove()

    assert loss_fn is not None, "loss function is required"
    assert reduction_type in ["sum", "mean",], 'reduction_type must be either "mean" or "sum"'
    input_jacobians = _jacobian_loss_wrt_inputs(
        loss_fn,
        out,
        targets,
        influence_instance.vectorize,
        reduction_type,
    )
    assert len(input_jacobians.shape) == 2
    return input_jacobians, layer_inputs


# ---- Utility Functions ----
def sort_files(files: List[str]) -> List[str]:
    """
    체크포인트 파일 목록 정렬하는 함수
    """
    def split_alphanum(s):
        return [int(x) if x.isdigit() else x for x in re.split("([0-9]+)", s)]
    return sorted(files, key=split_alphanum)


def _jacobian_loss_wrt_inputs(loss_fn: Union[Module, Callable], out: Tensor, targets: Tensor, vectorize: bool, reduction_type: str,) -> Tensor:
    """
    손실을 모델 출력에 대해 미분하여 jacobian을 구하는 함수
    """
    if reduction_type != "sum" and reduction_type != "mean":
        raise ValueError(
            f"`{reduction_type}` is not a valid value for reduction_type. "
            "Must be either 'sum' or 'mean'."
        )
    if isinstance(loss_fn, Module) and hasattr(loss_fn, "reduction"):
        msg = (
            f"loss_fn.reduction `{loss_fn.reduction}` does not match"
            f"reduction type `{reduction_type}`. Please ensure they are"
            " matching."
        )
        assert loss_fn.reduction == reduction_type, msg

    input_jacobians = torch.autograd.functional.jacobian(
        lambda out: loss_fn(out, targets), out
    )

    if reduction_type == "mean":
        input_jacobians = input_jacobians * len(input_jacobians)

    return input_jacobians


def _check_loss_fn(loss_fn, loss_fn_name, sample_wise_grads_per_batch=True):
    """
    손실함수의 reduction 타입 (sum/mean)을 문자열로 반환
    """
    if loss_fn is None:
        return "sum"

    assert isinstance(loss_fn, Module) or callable(loss_fn)

    reduction_type = "none"
    if hasattr(loss_fn, "reduction"):
        reduction = loss_fn.reduction
        if sample_wise_grads_per_batch:
            assert reduction in ["sum", "mean"], (
                'reduction for `loss_fn` must be "sum" or "mean" when '
                "`sample_wise_grads_per_batch` is True"
            )
            reduction_type = str(reduction)
        else:
            assert reduction == "none", (
                'reduction for `loss_fn` must be "none" when '
                "`sample_wise_grads_per_batch` is False"
            )
    else:
        if sample_wise_grads_per_batch:
            warnings.warn(
                f"`{loss_fn_name}` has no 'reduction' attribute; assuming 'sum' "
                f'reduction. If it uses mean, set `{loss_fn_name}.reduction = "mean"`.',
                stacklevel=1,
            )
            reduction_type = "sum"
        else:
            warnings.warn(
                f'`{loss_fn_name}` has no "reduction" attribute; assuming a '
                '"per-example" loss function.',
                stacklevel=1,
            )
    return reduction_type


def _tensor_batch_dot(t1: Tensor, t2: Tensor) -> Tensor:
    """
    두 배치 텐서의 샘플별 내적을 하는 함수
    """
    msg = (
        "Please ensure each batch member has the same feature dimension. "
        f"First input has {torch.numel(t1) / t1.shape[0]} features, and "
        f"second input has {torch.numel(t2) / t2.shape[0]} features."
    )
    assert torch.numel(t1) / t1.shape[0] == torch.numel(t2) / t2.shape[0], msg
    return torch.mm(
        t1.view(t1.shape[0], -1),
        t2.view(t2.shape[0], -1).T,
    )


def _get_module_from_name(model: Module, layer_name: str) -> Any:
    return reduce(getattr, layer_name.split("."), model)


def progress(iterable=None, desc=None, total=None, file=None, mininterval=0.5, **kwargs):
    """
    tqdm 진행률을 감싸는 wrapper 함수
    """
    return tqdm(iterable, desc=desc, total=total, file=file, mininterval=mininterval, **kwargs)