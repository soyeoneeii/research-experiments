# ---- Basic Imports ----
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, List, Union, Dict, Tuple
from torch.utils.data import DataLoader, TensorDataset

# ---- Custom Imports ----
from runtime.utils import DataMerger
from tracin_pytorch.tracincp_fast_distributed import TracInCPFast, sort_files


class DataValuation:
    def __init__(
            self,
            model: nn.Module, comm, checkpoint_dir: Union[str, Path], test_loader,
            batch_scheduler, device, final_fc_layer_name: str, loss_fn: Optional[nn.Module]=None,
            vectorize: bool=False,) -> None:
        self.model = model
        self.comm = comm
        self.device = device
        self.test_loader = test_loader

        self.samples_per_node: List[int] = batch_scheduler.samples_per_node
        self.n_nodes:int = batch_scheduler.n_nodes

        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss(reduction="sum")
        self.loss_fn = loss_fn

        checkpoints = sort_files([str(p) for p in Path(checkpoint_dir).glob("*.pt")])
        assert checkpoints, f"No checkpoints found in {checkpoint_dir}"

        self.tracin = TracInCPFast(
            model = model,
            final_fc_layer=final_fc_layer_name,
            train_dataset=DataLoader(TensorDataset(torch.empty(0))), # 미사용
            checkpoints=checkpoints,
            loss_fn=self.loss_fn,
            batch_size=1, # 미사용 - DataLoader 생성조건인데, Dataloader 자체를 사용하지 않음.
            test_loss_fn=None, # 생략 시, loss_fn과 동일하게 생성
            vectorize=vectorize,
        )

        self.reduction_type = self.tracin.reduction_type


    def _test_batch_factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        현재 로드된 체크포인트에서 테스트셋에 대한 jacobian과 layer_input을 계산하는 함수
        체크포인트가 로드될 때마다 호출된다.
        
        return:
            test_jacobians: (샘플 수, output 차원)
            test_inputs:    (샘플 수, input 차원)
        """
        self.model.eval()
        jacobians, layer_inputs = [], []

        for images, labels in self.test_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            jacobian, layer_input = self.tracin.compute_factors(
                batch=(labels,),
                loss_fn=self.loss_fn,
                reduction_type=self.reduction_type,
                forward_fn=lambda images=images: self.model.forward_full(images),
            )
            jacobians.append(jacobian.detach().cpu())
            layer_inputs.append(layer_input.detach().cpu())

        test_jacobians = torch.cat(jacobians, dim=0)
        test_inputs = torch.cat(layer_inputs, dim=0)
        return test_jacobians, test_inputs


    def _train_batch_factors(self) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        현재 로드된 체크포인트에서 노드에 있는 학습 데이터에 대한 jacobian과 layer_input을 계산하는 함수
        체크포인트가 로드될 때마다 호출된다.

        return:
            train_jacobians: (샘플 수, output 차원)
            train_inputs:    (샘플 수, input 차원)
            split_sizes:     노드별 샘플수 리스트
        """
        self.model.eval()
        node_state = self.model.get_node_state()

        assignment = [list(range(self.samples_per_node[i])) for i in range(self.n_nodes)]
        self.comm.broadcast_valuation_batch_assignment(node_state, assignment)

        forward_results = self.comm.collect_forward_results()
        merged = DataMerger.merge(forward_results, self.device)
        merged_activations, merged_labels, split_sizes, valid_nodes = merged

        self.comm.broadcast_backward_signal([None]*self.n_nodes)
        self.comm.collect_gradient_results()

        merged_activations = merged_activations.requires_grad_(True)
        train_jacobians, train_inputs = self.tracin.compute_factors(
            batch=(merged_labels,),
            loss_fn=self.loss_fn,
            reduction_type=self.reduction_type,
            forward_fn=lambda: self.model.forward_from_cut(merged_activations),
        )
        return train_jacobians.detach().cpu(), train_inputs.detach().cpu(), split_sizes


    def run(self) -> Dict:
        score_matrix: Optional[torch.Tensor] = None
        split_sizes: Optional[List[int]] = None

        for checkpoint in self.tracin.checkpoints:
            learning_rate = self.tracin.checkpoints_load_func(self.model, checkpoint)

            test_jacobians, test_inputs = self._test_batch_factors()
            train_jacobians, train_inputs, split_sizes = self._train_batch_factors()

            checkpoint_scores = self.tracin.compute_checkpoint_scores(
                test_jacobians=test_jacobians,
                test_layer_inputs=test_inputs,
                train_jacobians=train_jacobians,
                train_layer_inputs=train_inputs,
                learning_rate=learning_rate,
            )
            score_matrix = (checkpoint_scores if score_matrix is None else score_matrix + checkpoint_scores)
        
        # 샘플별 기여도
        sample_scores = score_matrix.sum(dim=0)

        # 노드별 기뎌로
        node_scores = torch.stack([
            chunk.sum() for chunk in torch.split(sample_scores, split_sizes)
        ])

        return {
            "score_matrix": score_matrix,
            "sample_scores": sample_scores,
            "node_scores": node_scores,
            "split_sizes": split_sizes,
        }
