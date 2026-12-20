"""Additional controls. Prepare exact copies of the initial harness, then run them."""
from pathlib import Path
import os
def change(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)
def prepare():
    p=Path(__file__).parent
    src=(p/'depth_feedback.py').read_text()
    src=change(src,'with torch.inference_mode():','if __name__=="__main__":\n    torch.set_grad_enabled(False)')
    src=change(src,"'shuffled','noise']","'shuffled','noise','shuffle10','noise10','only21','late10']")
    src=change(src,"elif name=='same10':a=.1*d","""elif name=='same10':a=.1*d
                elif name=='shuffle10':a=(.1*d).roll(137,-1)
                elif name=='noise10':a=unit(torch.randn(d.shape,generator=self.gen))*(.1*d).square().mean(-1,keepdim=True).sqrt()
                elif name=='only21':a=.1*d if i==21 else 0*d
                elif name=='late10':a=.1*d if i>=21 else 0*d""")
    src=change(src,'for fn in [archive,fresh]:','for fn in ([archive] if os.environ["TEST"]=="archived" else [fresh]):')
    src=change(src,'OUT=Path("depth_results")','OUT=Path("depth_results")/os.environ["TEST"]')
    src=change(src,'head=model.get_base_model().lm_head','''head=model.get_base_model().lm_head
if os.environ["TEST"]=="unadapted":
    # Remain in the PEFT disable context for this entire isolated process.
    disabled=model.disable_adapter()
    disabled.__enter__()
    flags=[b.disable_adapters for b in model.modules() if hasattr(b,"lora_A")]
    assert flags and all(flags)
    log_disabled=len(flags)
    print("ADAPTER_DISABLED",log_disabled,flush=True)''')
    src=change(src,'meta=dict(repo=', 'meta=dict(disabled=os.environ["TEST"]=="unadapted",repo=')
    src=change(src,'save(row)\n        log(\'NEW\'', '''save(row)
        log("TRAJECTORY",[tag,[[v['writer'] for v in a[n]] for n in ['silent','same10','feedback']],[v["top"] for v in a["silent"]]])
        log('NEW\'''')
    canvas=(p/'depth_canvas.py').read_text().replace('from depth_feedback import *','from depth_controlled import *')
    canvas=change(canvas,"('silent','feedback')","('silent','feedback','same10')")
    canvas=change(canvas,"if mode!='silent':","if mode=='feedback':")
    for name,s in [('depth_controlled',src),('canvas_controlled',canvas)]:
        compile(s,name,'exec')
        (p/(name+'.py')).write_text(s)
if __name__=='__main__':prepare()
