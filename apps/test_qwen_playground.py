"""Browser-to-model integration test using real Qwen, plus reproducible demo evidence."""
import argparse,json,sys,tempfile,threading,time,urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer
from playwright.sync_api import sync_playwright
from qwen_playground import GameService,QwenWSE,make_handler,choices,TILES,WALLS
def get(url):
    with urllib.request.urlopen(url,timeout=120) as r:return json.load(r)
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="playground-demo");a=p.parse_args()
    output=Path(a.output);output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder);engine=QwenWSE(root/"archives");service=GameService(root,engine)
        server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(service))
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start();url=f"http://127.0.0.1:{server.server_port}"
        report={};decisions=[];errors=[]
        def state(page):
            s=page.evaluate("state");assert s==get(url+"/api/session/"+s["id"])
            return s
        def wait(page,expr="state !== null"):
            page.wait_for_function("!busy && ("+expr+")",timeout=120000)
            assert not page.locator("#status").inner_text(),page.locator("#status").inner_text()
            return state(page)
        def click(page,label,expr):
            page.get_by_role("button",name=label,exact=True).click()
            return wait(page,expr)
        def qwen(page,label):
            before=state(page);legal=before["choices"]
            s=click(page,label,"state.turn === "+str(before["turn"]+1))
            m=s["last_model"]
            assert m["model"]=="Qwen/Qwen3-0.6B" and m["choice"] in legal
            assert m["choice"]==max(m["scores"],key=m["scores"].get)
            assert s["history"][-1]["actor"]=="Qwen"
            assert m["read_bytes"]>0 and m["attended_positions"]>0
            decisions.append(dict(game=s["game"],turn=s["turn"],**m))
            print("ACTION "+json.dumps(dict(game=s["game"],turn=s["turn"],choice=m["choice"],archive_hits=m["archive_hits"],query_seconds=m["query_seconds"])),flush=True)
            return s
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True,args=["--no-sandbox"])
                page=browser.new_page(viewport={"width":1100,"height":1000})
                page.on("pageerror",lambda e:errors.append(str(e)))
                page.goto(url);s=wait(page,"state && state.game === 'museum'")
                for i in range(3):
                    page.get_by_role("button",name="Inspect",exact=True).first.click()
                    s=wait(page,"state.revealed.length === "+str(i+1))
                parent=s["id"];s=click(page,"Fork this state","state.parent === '"+parent+"'")
                assert s["id"]!=parent and s["revealed"]==get(url+"/api/session/"+parent)["revealed"]
                s=qwen(page,"Ask Qwen to solve");assert s["done"]
                assert not get(url+"/api/session/"+parent)["done"]
                page.screenshot(path=str(output/"moonlight-museum.png"),full_page=True)
                report["museum"]=dict(correct=s["correct"],guess=s["guess"],turns=s["turn"],fork_isolated=True,state=s)
                page.get_by_role("button",name="🪐 Pocket Planet").click();s=wait(page,"state.game === 'planet'")
                s=click(page,"balanced","state.turn === 1")
                while not s["done"]:
                    s=qwen(page,"Ask Qwen to build")
                    assert s["budget"]>=0 and len(s["board"])<=9
                assert s["budget"]==15-sum(TILES[x][0] for x in s["board"])
                page.screenshot(path=str(output/"pocket-planet.png"),full_page=True)
                report["planet"]=dict(tiles=len(s["board"]),credits_remaining=s["budget"],nature=s["nature"],energy=s["energy"],community=s["community"],score=s["score"],state=s)
                page.get_by_role("button",name="🤖 Robot Courier").click();s=wait(page,"state.game === 'courier'")
                while not s["done"]:
                    s=qwen(page,"Ask Qwen to move")
                    assert tuple(s["position"]) not in WALLS
                page.screenshot(path=str(output/"robot-courier.png"),full_page=True)
                report["courier"]=dict(delivered=s["success"],moves=s["moves"],final_position=s["position"],state=s)
                sid=s["id"];page.reload();s=wait(page,"state.game === 'museum'")
                page.get_by_role("button",name="🤖 Robot Courier").click();s=wait(page,"state.game === 'courier'")
                assert s["id"]==sid
                second=GameService(root,engine)
                assert second.get(sid)["history"]==s["history"]
                assert any(x["archive_hits"]>=2 for x in decisions)
                assert not errors,errors
                browser.close()
        finally:
            server.shutdown();server.server_close()
        evidence=dict(model="Qwen/Qwen3-0.6B",engine="6-bit WSE",browser_http_integration=True,session_disk_reload=True,fork_isolation=True,legal_actions=len(decisions),reused_archive_decisions=sum(x["archive_hits"]>0 for x in decisions),model_decisions=decisions,projects=report,client_errors=errors)
        (output/"playground-results.json").write_text(json.dumps(evidence,indent=2))
        compact={k:{kk:vv for kk,vv in v.items() if kk!="state"} for k,v in report.items()}
        print("RESULT "+json.dumps(dict(projects=compact,model_decisions=len(decisions),reused_archive_decisions=evidence["reused_archive_decisions"],browser_http_integration=True,session_disk_reload=True,fork_isolation=True,client_errors=errors)),flush=True)
if __name__=="__main__":main()
