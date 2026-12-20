try:
    from .memory_planner import MemoryEstimate, MemoryPlanner
    from .memory_planner import MemoryEstimate as MemoryPlan
except ImportError:
    MemoryEstimate = None
    MemoryPlan = None
    MemoryPlanner = None

try:
    from .capabilities import PrecisionCapabilities
    from .cuda_graph import CUDAGraphEngine
    from .neuron_scope import NeuronScope
    from .parallel_engine import GLAPipelineBlock, MoERoutingBlock, ParallelEngine
    from .resource_manager import (
        AllotmentPlan,
        DynamicResourceManager,
        HardwareProfile,
        LiveVRAMMonitor,
        VRAMBudgetExceededError,
    )
    from .staging import FP8StagingBuffer, NVFP4StagingBuffer, ParameterStager, StagingBuffer
    from .streaming import (
        LayerStreamingEngine,
        StreamingConfig,
        apply_layer_streaming_if_requested,
        enable_layer_streaming,
    )
    from .vram import AutoOffloader, VRAMProfiler
except ImportError:
    CUDAGraphEngine = None
    NeuronScope = None
    ParallelEngine = None
    GLAPipelineBlock = None
    MoERoutingBlock = None
    AllotmentPlan = None
    DynamicResourceManager = None
    HardwareProfile = None
    LiveVRAMMonitor = None
    VRAMBudgetExceededError = None
    LayerStreamingEngine = None
    StreamingConfig = None
    apply_layer_streaming_if_requested = None
    enable_layer_streaming = None
    PrecisionCapabilities = None
    FP8StagingBuffer = None
    NVFP4StagingBuffer = None
    ParameterStager = None
    StagingBuffer = None
    AutoOffloader = None
    VRAMProfiler = None

try:
    from .disk_streaming import (
        DiskNVFP4StreamingEngine,
        build_nvfp4_disk_cache,
        load_disk_streamed_model,
    )
except ImportError:
    DiskNVFP4StreamingEngine = None
    build_nvfp4_disk_cache = None
    load_disk_streamed_model = None

try:
    from .expert_pager import TieredMoEExpertPager
except ImportError:
    TieredMoEExpertPager = None

try:
    from .gguf_loader import load_gguf_hf_model
except ImportError:
    load_gguf_hf_model = None

from .sandbox import PythonSandbox, SandboxResult

__all__ = [
    "MemoryEstimate",
    "MemoryPlan",
    "MemoryPlanner",
    "DynamicResourceManager",
    "LiveVRAMMonitor",
    "AllotmentPlan",
    "HardwareProfile",
    "VRAMBudgetExceededError",
    "LayerStreamingEngine",
    "StreamingConfig",
    "enable_layer_streaming",
    "apply_layer_streaming_if_requested",
    "PrecisionCapabilities",
    "ParameterStager",
    "StagingBuffer",
    "FP8StagingBuffer",
    "NVFP4StagingBuffer",
    "DiskNVFP4StreamingEngine",
    "build_nvfp4_disk_cache",
    "load_disk_streamed_model",
    "load_gguf_hf_model",
    "PythonSandbox",
    "SandboxResult",
    "VRAMProfiler",
    "AutoOffloader",
    "CUDAGraphEngine",
    "TieredMoEExpertPager",
    "NeuronScope",
    "ParallelEngine",
    "GLAPipelineBlock",
    "MoERoutingBlock",
]
