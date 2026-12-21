from pathlib import Path
import json,hashlib,os,sys,gc,torch
from textaware.train import parse_args,build_model_config
from textaware.model import TextAwareForConditionalGeneration
from textaware.data import FlamingoProcessor
from textaware.pilot import ARMS

def build(arm,k=72,seed=42):
    torch.manual_seed(seed)
    args=parse_args(['--device','tpu','--batch-size','8','--topk-patches',str(k),'--arms',arm,'--lookwhere-checkpoint','../dense-assets/lookwhere_dinov2.pt','--cache-dir',str(Path('personal/qwen-cache').resolve()),'--data-dir','personal'])
    args.selection_mode,args.connector_type=ARMS[arm]
    cfg=build_model_config(args)
    cfg.dtype=torch.bfloat16
    assert cfg.llm_revision==json.loads(Path('personal/qwen_verified.json').read_bytes())['revision']
    model=TextAwareForConditionalGeneration(cfg)
    proc=FlamingoProcessor(cfg)
    proc.question_aware=True
    model.setup_tokenizer(proc.tokenizer)
    params=model.configure_trainable_parameters()
    model.language_model.to(dtype=torch.bfloat16)
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.num_media_tokens==k
    return model,params,proc

def measure(m,trainable):
    p=list(m.parameters())
    assert {id(t) for t in trainable}=={id(t) for t in p if t.requires_grad}
    assert all(t.is_floating_point() for t in p)
    fixed=sum(t.numel()*t.element_size() for t in p if not t.requires_grad)
    train=sum(t.numel()*t.element_size() for t in p if t.requires_grad)
    buffers=sum(t.numel()*t.element_size() for t in m.buffers())
    return dict(nontrainable=sum(t.numel() for t in p if not t.requires_grad),trainable=sum(t.numel() for t in p if t.requires_grad),
            train_bytes=train,fixed_bytes=fixed,buffer_bytes=buffers,train_dtypes=sorted({str(t.dtype) for t in p if t.requires_grad}),
            state_gib=(fixed+buffers+4*train)/2**30,
            xattn_layers=len(m.xattn_blocks),classifier_tied=m.get_input_embeddings().weight is m.get_output_embeddings().weight,
            marker=int(m.image_token_id),model_vocab=m.get_input_embeddings().num_embeddings)
if __name__=='__main__':
    out={}
    for arm in "ACBD":
        m,p,proc=build(arm)
        row=measure(m,p)
        out[arm]=row; print(arm,row,flush=True)
        del m,p,proc;gc.collect()
    Path('personal/state-estimates.json').write_text(json.dumps(out,indent=2,sort_keys=True))

