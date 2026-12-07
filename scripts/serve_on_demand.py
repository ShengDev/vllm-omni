from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.entrypoints.cli.main import main


def skip_prefill(_model: MiniMaxH3DiTModel, _timestep_groups) -> None:
    return None


MiniMaxH3DiTModel.prefill_adaln_projections = skip_prefill

if __name__ == "__main__":
    main()
