const el=id=>document.getElementById(id);
let chosen, url, version=0;
function reset(){
  ++version;
  el("error").hidden=el("results").hidden=true;
  el("waiting").hidden=false;
  el("run").disabled=!chosen;
}
function select(file){
  chosen=file;
  reset();
  if(url) URL.revokeObjectURL(url);
  el("filename").textContent=file?file.name:"No file selected";
  el("photo").hidden=el("clear").hidden=!file;
  el("prompt").hidden=!!file;
  if(file){
    url=URL.createObjectURL(file);
    el("photo").src=url;
  }
}
el("picker").onclick=()=>el("file").click();
el("file").onchange=e=>select(e.target.files[0]);
el("clear").onclick=()=>{el("file").value="";select(null)};
el("picker").ondragover=e=>e.preventDefault();
el("picker").ondrop=e=>{e.preventDefault();select(e.dataTransfer.files[0])};
document.querySelectorAll("input[name=category]").forEach(i=>i.onchange=reset);
el("run").onclick=async()=>{
  reset();
  const id=version, form=new FormData();
  form.append("image",chosen);
  form.append("category",document.querySelector("input:checked").value);
  el("run").disabled=true;
  try{
    const res=await fetch("/predict",{method:"POST",body:form}), r=await res.json();
    if(version!==id) return;
    if(!res.ok) throw new Error(r.error);
    el("waiting").hidden=true;el("results").hidden=false;
    el("label").textContent=r.decision;
    el("label").parentElement.classList.toggle("warn",!!r.flag);
    el("confidence").textContent="Proxy confidence "+(100*r.confidence).toFixed(1)+"%";
    for(const name of ["score","threshold","tail"])el(name).textContent=r[name].toFixed(4);
    el("heatmap").src=r.heatmap;
    el("uncertainty").textContent=r.correct+" of "+r.bin_size+" similar decisions were correct on paired normal and synthetic validation images. This rate cannot establish real defect risk."+(r.above_range?" Score above all calibration normals.":"");
  }catch(e){
    if(version===id){el("error").textContent=e.message;el("error").hidden=false;}
  }finally{if(version===id)el("run").disabled=!chosen;}
};
