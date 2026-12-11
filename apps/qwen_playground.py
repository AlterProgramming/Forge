"""Three playable local Qwen/WSE projects. Run python apps/qwen_playground.py."""
import argparse, copy, hashlib, json, os, re, shutil, sys, threading, time, uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
GAMES={
 "museum":{"name":"Moonlight Museum","intro":"The museum's tiny silver moon has vanished. Search the three exhibits, then ask Qwen to identify where it was put.","archive":"Museum guide: The silver moon is a fragile silver sculpture. It must never be left near water. The conservator moves delicate pieces to a dry locked cabinet. The archive room contains a dry locked cabinet. The greenhouse has open water trays. The clock gallery has no cabinet."},
 "planet":{"name":"Pocket Planet","intro":"Build a nine-tile miniature planet with a limited budget. Pick a priority, then place tiles yourself or ask Qwen to plan the next tile.","archive":"Planet building guide: a meadow costs 1 and provides 2 nature points. A grove costs 2 and provides 3 nature points. A pond costs 2 and provides 3 nature points. A solar tile costs 2 and provides 3 energy points. A home costs 2 and provides 2 community points. Balance nature, energy, and community. Each turn adds exactly one tile; never exceed the budget."},
 "courier":{"name":"Robot Courier","intro":"Guide a little robot through a maze. Ask Qwen to choose one legal move, or guide it yourself. Reach the delivery square.","archive":"Courier guide: the grid has rows and columns numbered from zero. Up decreases row, down increases row, left decreases column, right increases column. A move must be within the grid and not enter a wall. Aim for the goal; avoid recently visited squares if possible. Qwen chooses one of the explicitly listed legal moves."}
}
CLUES={
 "clock":"Clock gallery log: the gallery has no cabinet. The guard saw the empty display at 20:10.",
 "greenhouse":"Greenhouse log: open water trays were in use all evening. No dry cabinet is available.",
 "archive":"Archive room log: the conservator signed a transfer note for the silver moon at 20:05. It was placed in the locked dry cabinet."
}
ROOMS=["clock","greenhouse","archive"]
TILES={"meadow":(1,2,0,0),"grove":(2,3,0,0),"pond":(2,3,0,0),"solar":(2,0,3,0),"home":(2,0,0,2)}
WALLS={(0,1),(1,1),(2,3),(3,1)}
MOVES={"up":(-1,0),"down":(1,0),"left":(0,-1),"right":(0,1)}
GOAL=(3,3)

def new_state(game):
    if game not in GAMES:raise ValueError("Unknown project")
    s=dict(game=game,history=[],turn=0,done=False,last_model=None)
    if game=="museum":s.update(revealed=[],guess=None,correct=None)
    if game=="planet":s.update(board=[],budget=15,priority="balanced",nature=0,energy=0,community=0,score=None)
    if game=="courier":s.update(position=[0,0],visited=[[0,0]],moves=0,success=False)
    return s

def choices(s):
    if s["done"]:return []
    if s["game"]=="museum":return ROOMS
    if s["game"]=="planet":return [k for k,v in TILES.items() if v[0]<=s["budget"]]
    r,c=s["position"]
    return [k for k,(dr,dc) in MOVES.items() if 0<=r+dr<4 and 0<=c+dc<4 and (r+dr,c+dc) not in WALLS]

def event(s,actor,action,detail):
    s["history"].append(dict(actor=actor,action=action,detail=detail))
    s["turn"]+=1

def apply_choice(s,k,actor):
    if k not in choices(s):raise ValueError("Choice is not legal")
    if s["game"]=="museum":
        s.update(guess=k,correct=k=="archive",done=True)
        detail="The sculpture was in the archive's locked cabinet." if s["correct"] else "That room is not the location in the transfer log."
    elif s["game"]=="planet":
        cost,n,e,h=TILES[k];s["board"].append(k);s["budget"]-=cost
        s["nature"]+=n;s["energy"]+=e;s["community"]+=h
        s["done"]=len(s["board"])==9 or not choices(s)
        if s["done"]:s["score"]=min(s["nature"],s["energy"],s["community"])*3+len(s["board"])
        detail=f"Placed {k}; {s['budget']} credits remain."
    else:
        dr,dc=MOVES[k];r,c=s["position"];s["position"]=[r+dr,c+dc];s["visited"].append(s["position"][:]);s["moves"]+=1
        s["success"]=tuple(s["position"])==GOAL;s["done"]=s["success"] or s["moves"]>=20
        detail="Delivery complete!" if s["success"] else f"Robot moved to {s['position']}."
    event(s,actor,k,detail)

def state_text(s):
    if s["game"]=="museum":return "Clues investigated:\n"+"\n".join(CLUES[k] for k in s["revealed"])
    if s["game"]=="planet":return f"Current tiles, in placement order: {', '.join(s['board']) or 'none'}. Remaining credits: {s['budget']}. Current nature={s['nature']}, energy={s['energy']}, community={s['community']}. Goal: {s['priority']}."
    return f"Robot at {s['position']}; goal at {list(GOAL)}; walls at {sorted(WALLS)}; recently visited: {s['visited'][-6:]}."

def question(s,opts):
    if s["game"]=="museum":q="Which room contains the silver moon? Use the investigated clues."
    elif s["game"]=="planet":q="Choose the next tile to build. Complete nine tiles if possible; keep at least one credit per remaining tile. For balanced priority, raise the weakest resource; for a named priority, raise that resource without neglecting the others."
    else:q="Which legal single move takes the robot toward its goal? Avoid returning to previously visited cells when another useful move exists."
    return "\nQuestion: "+q+"\n"+"\n".join(f"{chr(65+i)}. {k}" for i,k in enumerate(opts))+"\nReturn one capital letter only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

class QwenWSE:
    """Use the previous WSE archive implementation, not a new text-only wrapper."""
    def __init__(self,folder):
        import torch
        import qwen_kv_context_runtime_16 as wse
        self.torch=torch;self.wse=wse;self.root=Path(folder);self.root.mkdir(parents=True,exist_ok=True)
        wse.base.biases=None;wse.base.capture=False;wse.qm.eager_attention_forward=wse.attention
        self.header="<|im_start|>system\nYou are a careful game companion. Use the supplied game rules and current state. Choose one letter from the explicitly listed options. Do not invent extra moves.<|im_end|>\n<|im_start|>user\n"
    def archive(self,text):
        w=self.wse;ids=w.encode(text);key=hashlib.sha256(("wse-playground-v1-6bit\n"+text).encode()).hexdigest()
        path=self.root/key;ready=path/"ready.json"
        if ready.exists():
            meta=json.loads(ready.read_text())
            if meta["key"]!=key or meta["tokens"]!=len(ids):raise RuntimeError("Archive metadata mismatch")
            a=w.Archive.__new__(w.Archive);a.path=path;a.n=len(ids);a.bits=6
            return a,True,0.
        tmp=self.root/(key+".tmp")
        if tmp.exists():shutil.rmtree(tmp)
        a=w.Archive(tmp,ids,6);t=time.perf_counter();w.build(a)
        seconds=time.perf_counter()-t
        (tmp/"ready.json").write_text(json.dumps(dict(key=key,tokens=len(ids),bits=6)))
        os.replace(tmp,path);a.path=path
        return a,False,seconds
    def decide(self,s,opts):
        w=self.wse
        with self.torch.no_grad():
            parts=[self.header,"\nGame rules: "+GAMES[s["game"]]["archive"],"\nCurrent working state: "+state_text(s)]
            aa=[self.archive(x) for x in parts];arcs=[x[0] for x in aa]
            ids=w.encode(question(s,opts));t=time.perf_counter()
            try:z,stats=w.archive_query(arcs,ids)
            finally:w.ACTIVE=None;w.STATS=None
            labels=[w.encode(chr(65+i)) for i in range(len(opts))]
            if any(len(x)!=1 for x in labels):raise RuntimeError("Action letters not single tokens")
            scores=z[[x[0] for x in labels]];rank=self.torch.argsort(scores,descending=True).tolist();k=rank[0]
            return opts[k],dict(model="Qwen/Qwen3-0.6B",engine="WSE archived inputs, 6-bit; constrained choice",choice=opts[k],letter=chr(65+k),raw_token=w.tok.decode([int(z.argmax())]),scores={opts[i]:round(float(scores[i]),4) for i in range(len(opts))},archive_hits=sum(x[1] for x in aa),archives=len(aa),archive_build_seconds=sum(x[2] for x in aa),archive_bytes=sum(a.size() for a in arcs),attended_positions=stats["attended_positions"],read_bytes=stats["disk_bytes_read"],tracked_work_bytes=stats["peak_named_work_bytes"],query_seconds=time.perf_counter()-t)

class GameService:
    def __init__(self,root,engine):
        self.root=Path(root);self.sessions=self.root/"sessions";self.sessions.mkdir(parents=True,exist_ok=True)
        self.engine=engine;self.lock=threading.RLock()
    def path(self,sid):
        if not re.fullmatch("[0-9a-f]{32}",sid or ""):raise ValueError("Invalid session ID")
        return self.sessions/(sid+".json")
    def get(self,sid):
        p=self.path(sid)
        if not p.is_file():raise ValueError("Unknown session")
        return json.loads(p.read_text())
    def save(self,s):
        p=self.path(s["id"]);tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(s,indent=2));os.replace(tmp,p)
        return s
    def new(self,game):
        s=new_state(game);s["id"]=uuid.uuid4().hex
        return self.save(s)
    def fork(self,sid):
        s=self.get(sid);s["parent"]=sid;s["id"]=uuid.uuid4().hex
        return self.save(s)
    def act(self,sid,action,value=None):
        s=self.get(sid)
        if s["done"]:raise ValueError("Session is finished. Start a new game or fork an earlier state.")
        if action=="reveal" and s["game"]=="museum":
            if value not in CLUES or value in s["revealed"]:raise ValueError("Clue unavailable")
            s["revealed"].append(value);event(s,"You","inspect "+value,CLUES[value])
        elif action=="priority" and s["game"]=="planet":
            if value not in ["balanced","nature","energy","community"]:raise ValueError("Unknown priority")
            s["priority"]=value;event(s,"You","priority",value)
        elif action=="choose":apply_choice(s,value,"You")
        elif action=="qwen":
            opts=choices(s)
            if not opts:raise ValueError("No available action")
            k,meta=self.engine.decide(s,opts)
            apply_choice(s,k,"Qwen");s["last_model"]=meta
        else:raise ValueError("Unknown action")
        return self.save(s)

def public(s):
    return dict(s,choices=choices(s),name=GAMES[s["game"]]["name"],intro=GAMES[s["game"]]["intro"],walls=sorted(WALLS),goal=GOAL,clues={k:CLUES[k] for k in s.get("revealed",[])})

def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,body,kind="application/json; charset=utf-8"):
            data=body if isinstance(body,bytes) else json.dumps(body).encode()
            self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(data)
        def do_GET(self):
            try:
                if self.path=="/":return self.reply(200,(ROOT/"apps"/"qwen_playground.html").read_bytes(),"text/html; charset=utf-8")
                if self.path=="/api/projects":return self.reply(200,{k:{"name":v["name"],"intro":v["intro"]} for k,v in GAMES.items()})
                if self.path=="/health":return self.reply(200,{"status":"ready","model":"Qwen/Qwen3-0.6B","engine":"WSE"})
                if self.path.startswith("/api/session/"):
                    with service.lock:return self.reply(200,public(service.get(self.path.split("/")[-1])))
                self.reply(404,{"error":"Not found"})
            except ValueError as e:self.reply(400,{"error":str(e)})
            except Exception as e:self.reply(500,{"error":str(e)})
        def do_POST(self):
            try:
                if self.headers.get("Content-Type","").split(";")[0]!="application/json":raise ValueError("Use JSON")
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=8192:raise ValueError("Invalid request size")
                d=json.loads(self.rfile.read(length))
                with service.lock:
                    if self.path=="/api/new":s=service.new(d.get("game"))
                    elif self.path=="/api/fork":s=service.fork(d.get("id"))
                    elif self.path=="/api/action":s=service.act(d.get("id"),d.get("action"),d.get("value"))
                    else:return self.reply(404,{"error":"Not found"})
                self.reply(200,public(s))
            except (ValueError,TypeError,KeyError) as e:self.reply(400,{"error":str(e)})
            except Exception as e:self.reply(500,{"error":str(e)})
        def log_message(self,fmt,*args):pass
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8765);p.add_argument("--data",default="playground-data");a=p.parse_args()
    root=Path(a.data);service=GameService(root,QwenWSE(root/"archives"))
    server=ThreadingHTTPServer(("127.0.0.1",a.port),make_handler(service))
    print(f"Qwen Playground: http://127.0.0.1:{a.port}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=="__main__":main()
