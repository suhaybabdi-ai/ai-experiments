"""Two browser tabs, real local HTTP, synthetic video and a controlled reader."""
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
import server
import synth
from test_server import Fake

DRIVER = r"""<!doctype html><script>
(async()=>{
 const report={};
 const sleep=ms=>new Promise(r=>setTimeout(r,ms));
 async function until(f){for(let i=0;i<200;i++){if(f())return;await sleep(50)}throw Error('timeout '+JSON.stringify(report))}
 const el=(w,id)=>w.document.getElementById(id);
 const click=w=>el(w,'clip-p09').click();
 const send=(w,file)=>{
   const dt=new w.DataTransfer();dt.items.add(file);
   el(w,'file').files=dt.files;
   el(w,'file').dispatchEvent(new w.Event('change'));
 };
 try{
 const a=open('/','first'), b=open('/','second');
 await until(()=>el(a,'clip-p09')&&el(b,'clip-p09'));
 click(a);click(a);
 await until(()=>el(a,'strip').hidden===false);
 report.slowLocked=el(a,'file').disabled;
 click(b);
 await until(()=>!el(b,'file').disabled);
 report.conflict=el(b,'result').textContent.trim();
 report.conflictStep=b.document.querySelector('li.bad')?.textContent;
 await fetch('/release');
 await until(()=>!el(a,'file').disabled);
 report.first=el(a,'result').textContent.trim().slice(0,75);
 report.firstSteps=[...a.document.querySelectorAll("#steps li")].map(l=>l.className).join(",");
 const name="雪 & <b>odd</b> ' #%.mp4";
 const bytes=await (await fetch('/sample')).arrayBuffer();
 send(b,new b.File([bytes],name,{type:'video/mp4'}));
 await until(()=>!el(b,'file').disabled);
 report.nameSafe=el(b,'dropbody').textContent.includes(name)&&!el(b,'dropbody').querySelector('b');
 report.second=el(b,'result').textContent.trim().slice(0,75);
 send(b,new b.File(['junk'],'broken.mp4'));
 await until(()=>!el(b,'file').disabled);
 report.badStep=b.document.querySelector('li.bad')?.textContent;
 report.badLabel=el(b,'out').textContent;
 await fetch('/fail');
 click(a);
 await until(()=>!el(a,'file').disabled);
 report.failure=el(a,'result').textContent.trim();
 report.failureLabel=el(a,'out').textContent;
 report.failureStep=a.document.querySelector('li.bad')?.textContent;
 }catch(e){report.error=String(e)}
 await fetch('/report',{method:'POST',body:JSON.stringify(report)});
})()
</script>"""


class Harness(server.Handler):
    def do_GET(self):
        if self.path=='/driver':
            return self.reply(200,DRIVER.encode())
        if self.path=='/sample':
            return self.reply(200,self.server.sample)
        if self.path=='/release':
            self.server.reader.gate.set()
            return self.reply(200,{})
        if self.path=='/fail':
            self.server.fail=True
            return self.reply(200,{})
        super().do_GET()

    def do_POST(self):
        if self.path=='/report':
            self.server.report=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(200,{})
            self.server.ready.set()
            return
        if self.path=='/api/run':
            self.server.posts+=1
            if self.server.fail:
                return self.reply(503,{"error":"synthetic server failure"})
        super().do_POST()


if __name__=="__main__":
    edge=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        root=Path(d)
        synth.video(root/"p09.mp4",seconds=1)
        reader=Fake()
        reader.gate.clear()
        with server.serve(0,clips=root,reader=reader,vision=reader,tmp=root) as srv:
            srv.RequestHandlerClass=Harness
            srv.sample=(root/"p09.mp4").read_bytes()
            srv.ready=threading.Event()
            srv.reader=reader
            srv.fail=False
            srv.posts=0
            threading.Thread(target=srv.serve_forever,daemon=True).start()
            proc=subprocess.Popen([str(edge),"--headless=new","--no-first-run","--disable-background-networking",
                "--disable-popup-blocking","--user-data-dir="+str(root/"profile"),
                "http://127.0.0.1:%s/driver"%srv.server_port],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                assert srv.ready.wait(25),"browser timeout"
                print(json.dumps(srv.report,ensure_ascii=True))
                print("POST count",srv.posts)
                assert "error" not in srv.report and srv.posts==5
                assert srv.report["nameSafe"] and srv.report["slowLocked"]
                assert "Another clip" in srv.report["conflict"]
                assert "Find the face" in srv.report["badStep"]
                assert "synthetic server failure" in srv.report["failure"]
            finally:
                reader.gate.set()
                proc.terminate()
                proc.wait(timeout=5)
                srv.shutdown()
                srv.app.pool.shutdown()
