"""Settings loader for local Mac development and future CUDA training."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import tomllib

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.toml"


class ProjectConfig(BaseModel):
    name: str = "anima-vis-occany"
    codename: str = "VIS-OCCANY"
    functional_name: str = "VIS-occany"
    wave: int = 7
    paper_arxiv: str = "2603.23502"
    package_name: str = "anima_vis_occany"
    python_version: str = "3.11"


class ComputeConfig(BaseModel):
    backend: str = "auto"
    precision: str = "fp32"
    supports_cuda: bool = True
    supports_mlx: bool = True


class DataConfig(BaseModel):
    shared_volume: str = "/Volumes/AIFlowDev/RobotFlowLabs/datasets"
    repos_volume: str = "/Volumes/AIFlowDev/RobotFlowLabs/repos/wave7"
    artifacts_volume: str = "/Volumes/AIFlowDev/RobotFlowLabs/artifacts"
    sequence_length_min: int = 6
    sequence_length_max: int = 10
    frame_hz: int = 2


class HardwareConfig(BaseModel):
    zed2i: bool = True
    unitree_l2_lidar: bool = True
    cobot_xarm6: bool = False


class CheckpointConfig(BaseModel):
    default_checkpoint_id: str = "occany_must3r"
    default_root: str = "/mnt/forge-data/models/occany"
    hf_repo_id: str = "valeoai/OccAny"
    primary_weights: str = "occany.pth"
    grounding_dino: str = "/mnt/forge-data/models/groundingdino/groundingdino_swinb_cogcoor.pth"
    sam2: str = "/mnt/forge-data/models/sam2/sam2.1_hiera_large.pt"


class InferenceConfig(BaseModel):
    sequence_n_fwd: int = 10
    sequence_forward_shift_m: float = 3.0
    monocular_n_fwd: int = 50
    monocular_forward_shift_m: float = 1.0
    lateral_shift_m: float = 2.0
    horizontal_angles_deg: tuple[int, int, int] = (0, 60, -60)


class VisOccAnySettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ANIMA_VIS_OCCANY_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @classmethod
    def from_toml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "VisOccAnySettings":
        payload: dict[str, Any] = {}
        if path.exists():
            payload = tomllib.loads(path.read_text())
        return cls(**payload)


def load_settings(path: Path = DEFAULT_CONFIG_PATH) -> VisOccAnySettings:
    return VisOccAnySettings.from_toml(path)
