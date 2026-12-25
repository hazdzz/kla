from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.kla.configuration_kla import KLAConfig
from fla.models.kla.modeling_kla import KLAForCausalLM, KLAModel

AutoConfig.register(KLAConfig.model_type, KLAConfig, exist_ok=True)
AutoModel.register(KLAConfig, KLAModel, exist_ok=True)
AutoModelForCausalLM.register(KLAConfig, KLAForCausalLM, exist_ok=True)

__all__ = ['KLAConfig', 'KLAForCausalLM', 'KLAModel']
