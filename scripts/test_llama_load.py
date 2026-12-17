from llama_rldpd.loader import load_models
from llama_rldpd.dataset import build_loader
from llama_rldpd.config import LlamaRLConfig


cfg=LlamaRLConfig()


teacher,student,tok=load_models()


loader=build_loader(
    cfg.wiki_train,
    tok,
    1
)


batch=next(iter(loader))


print(batch["input_ids"].shape)


print("ENV OK")