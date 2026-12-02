"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const {readNpz} = require("./read-npz.cjs");
const [mode, project, scoreRoot, output] = process.argv.slice(2);
assert(["primary", "select", "final"].includes(mode) && project && scoreRoot && output,
  "Usage: node assess.cjs primary|select|final PROJECT SCORE_DIRECTORY OUTPUT.json");
const base = path.join(project, "B/incoming/PASP-scale-v1/nov26-best-common34-v1");
const geometryPath = path.join(project, "PASP-HiFALRE/证据/native-onset.TSHSeBnJ/evidence/result/native_validation_onsets.npz");
const loadJson = file => JSON.parse(fs.readFileSync(file, "utf8").replace(/^\uFEFF/,""));
const hash = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const plan = loadJson(path.join(base,"protocol.json"));
assert.equal(hash(geometryPath), plan.validation_geometry_sha256);
assert.equal(hash(path.join(base,"selection-inputs.npz")), plan.early_inputs_sha256);
const g = readNpz(geometryPath, ["formal_rows","star","event","observed_prefix","quiet_origin","active_origin"]);
const d = readNpz(path.join(base,"selection-inputs.npz"), ["rows","stars","quarter","y48","activity_rate"]);
const fold = loadJson(path.join(__dirname,"folds.json"));
const n = d.rows.length;
assert.equal(n, 210506);
const indices = Array.from({length:n}, (_,i)=>i);
const eligible = i => g.quiet_origin[i] === 1 && g.observed_prefix[i] >= 48;
const onset = Uint8Array.from(g.event, x => Number(x >= 1 && x <= 48));
const rate = Float64Array.from(d.rows, (_,i)=>d.activity_rate[3*i]);
let verifiedEvents=0;
for (const i of indices) {
  assert(d.rows[i]===i && g.formal_rows[i]===i && d.stars[i]===g.star[i]);
  if (eligible(i)) { assert.equal(d.y48[i],onset[i]); verifiedEvents+=onset[i]; }
}
assert.equal(verifiedEvents,7062);
const early={}, late={};
for (const [dir, groups] of Object.entries(fold)) {
  const selecting = new Set(groups.select), evaluation = new Set(groups.evaluate);
  assert.equal(selecting.size,86); assert.equal(evaluation.size,171);
  assert([...selecting].every(k=>!evaluation.has(k)));
  early[dir] = indices.filter(i=>d.quarter[i]>=1 && d.quarter[i]<=6 && selecting.has(d.stars[i]));
  late[dir] = ["7-12","13-17"].map((name,k)=>({name,rows:indices.filter(i=>evaluation.has(d.stars[i])
    && d.quarter[i]>=(k?13:7) && d.quarter[i]<=(k?17:12))}));
}
function sortBy(rows,p) {return rows.slice().sort((a,b)=>p[b]-p[a]);}
function scan(order,y,p,callback) {
  let tp=0;
  for(let i=0;i<order.length;i++){
    tp+=y[order[i]];
    if(i+1===order.length || p[order[i+1]]!==p[order[i]]) callback(p[order[i]],tp,i+1-tp);
  }
}
function ap(rows,y,p) {
  let area=0,last=0;
  scan(sortBy(rows,p),y,p,(_,tp,fp)=>{area+=(tp-last)*tp/(tp+fp);last=tp;});
  assert(last>0);return area/last;
}
function threshold(rows,p) {
  const sample=rows.filter(eligible);
  const negatives=sample.reduce((s,i)=>s+1-onset[i],0);
  let best=-1,cut=null;
  scan(sortBy(sample,p),onset,p,(value,tp,fp)=>{
    if(100*fp<=negatives && tp>best) {best=tp;cut=value;}
  });
  return cut;
}
function median(x) {
  if(!x.length)return null;
  x.sort((a,b)=>a-b);return (x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2;
}
function alarm(rows,p,cut) {
  let positive=0,negative=0,tp=0,fp=0;const leads=[];
  for(const i of rows.filter(eligible)) {
    if(onset[i])positive++;else negative++;
    if(cut===null||p[i]<cut)continue;
    if(onset[i]){tp++;leads.push(g.event[i]*29.4244/60);}else fp++;
  }
  return {positive,negative,tp,fp,cut,precision:tp+fp?tp/(tp+fp):null,recall:tp/positive,
    fpr:fp/negative,alertsPer1000:1000*(tp+fp)/(positive+negative),medianLeadHours:median(leads)};
}
function describe(rows, predictions) {
  const positive=rows.reduce((s,i)=>s+d.y48[i],0),prev=positive/rows.length;
  const r={windows:rows.length,positive,prevalence:prev,historyRate:ap(rows,d.y48,rate),
    persistence:ap(rows,d.y48,g.active_origin)};
  for(const [key,p] of Object.entries(predictions)){
    r[key]={ap48:ap(rows,d.y48,p.p48)};
    if(p.p480) {
      r[key].ap480=ap(rows,p.y480,p.p480);
      r.prevalence480=rows.reduce((s,i)=>s+p.y480[i],0)/rows.length;
      r.historyRate480=ap(rows,p.y480,rate);
    }
  }
  return r;
}
function readEpoch(arch,epoch) {
  const file=path.join(scoreRoot,arch,"validation_"+6838*epoch+".npz");
  const p=readNpz(file,["rows","y48","p48","y480","p480"]);
  for(const i of indices)assert(p.rows[i]===i && p.y48[i]===d.y48[i] && p.p48[i]>=0 && p.p48[i]<=1 && p.p480[i]>=0 && p.p480[i]<=1);
  return p;
}
function select(scores) {
  let anchor=-Infinity,best=-Infinity,bestEpoch=0,wait=0;
  for(let i=0;i<scores.length;i++){
    const value=scores[i];
    if(value>best){best=value;bestEpoch=i+1;}
    if(value>=anchor+0.001){anchor=value;wait=0;}else wait++;
    if(wait>=5||i+1===34)return {epoch:bestEpoch,stopped:i+1,reason:wait>=5?"patience":"cap",ap:best};
  }
  return null;
}
function selectArms() {
  const curves={};
  for(const name of ["DLinear","PatchTST","HiFLARE"]){
    const curve={original:[],swapped:[]}, picks={};
    for(let e=1;e<=34;e++){
      if(!fs.existsSync(path.join(scoreRoot,name,"validation_"+e*6838+".npz")))break;
      const p=readEpoch(name,e);
      for(const dir of Object.keys(fold)){
        if(picks[dir])continue;
        curve[dir].push(ap(early[dir],d.y48,p.p48));
        const picked=select(curve[dir]);if(picked)picks[dir]=picked;
      }
      if(Object.keys(picks).length===2)break;
    }
    curves[name]={curve,picks};
  }
  return curves;
}
function checkPrimary() {
  const raw=readNpz(path.join(base,"selected-original-scores.npz"),["rows","100_flare_matched_4","100_hiflare_15"]);
  const hi=readNpz(path.join(__dirname,"hiflare-full-epoch15.npz"),["rows","p48","p480","y480","y48"]);
  const known=loadJson(path.join(base,"recount.json")).results;
  for(const i of indices)assert(raw.rows[i]===i && hi.rows[i]===i && d.y48[i]===hi.y48[i] && raw["100_hiflare_15"][i]===hi.p48[i]);
  const models={FLARE:{p48:raw["100_flare_matched_4"]},HiFLARE:hi};
  const result={};
  for(const dir of Object.keys(fold)){
    result[dir]={};
    for(const {name,rows} of late[dir]){
      const ref=known[dir]["100"].raw.periods[name==="7-12"?"q7_to_q12":"q13_to_q17"];
      const cells={all:describe(rows,models),withoutActive:describe(rows.filter(i=>!g.active_origin[i]),models),alerts:{}};
      for(const [method,key] of [["FLARE","flare_matched"],["HiFLARE","hiflare"]]){
        assert(Math.abs(cells.all[method].ap48-ref.natural_activity_ap48[key])<1e-12);
        const op=alarm(rows,models[method].p48,threshold(early[dir],models[method].p48));
        const valid=ref.preselected_thresholds.max_1pct_false_alarms[key].evaluation;
        assert(op.tp===valid.tp && op.fp===valid.fp && op.cut===valid.threshold_inclusive);
        cells.alerts[method]=op;
      }
      result[dir][name]=cells;
    }
  }
  return result;
}

function intervals(rows,models) {
  const stars=[...new Set(rows.map(i=>d.stars[i]))].sort((a,b)=>a-b);
  const lookup=new Map(stars.map((k,j)=>[k,j]));
  const sorted={};
  for(const [m,p] of Object.entries(models)){
    const order=sortBy(rows,p.p48);
    sorted[m]={id:Uint16Array.from(order,i=>lookup.get(d.stars[i])),label:Uint8Array.from(order,i=>d.y48[i]),
      end:Uint8Array.from(order,(v,j)=>Number(j===order.length-1||p.p48[v]!==p.p48[order[j+1]]))};
  }
  let seed=20261202;
  const next=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296;};
  const diffs={DLinear:[],PatchTST:[]};
  for(let b=0;b<600;b++){
    const w=new Uint16Array(stars.length);for(let j=0;j<stars.length;j++)w[Math.floor(next()*stars.length)]++;
    const values={};
    for(const [m,v] of Object.entries(sorted)){
      let area=0,pos=0,tot=0,prev=0;
      for(let k=0;k<v.id.length;k++){
        const n=w[v.id[k]];tot+=n;pos+=n*v.label[k];
        if(v.end[k]&&pos>prev){area+=(pos-prev)*pos/tot;prev=pos;}
      }
      assert(pos>0);values[m]=area/pos;
    }
    for(const key of Object.keys(diffs))diffs[key].push(values.HiFLARE-values[key]);
  }
  function quant(x,p){const a=(x.length-1)*p,lo=Math.floor(a);return x[lo]+(a-lo)*(x[Math.ceil(a)]-x[lo]);}
  for(const key of Object.keys(diffs)){const x=diffs[key].sort((a,b)=>a-b);diffs[key]=[quant(x,0.025),quant(x,0.975)];}
  return diffs;
}
function evaluateArms(selection) {
  const report={};
  for(const dir of Object.keys(fold)){
    const models={}; report[dir]={};
    for(const [name,sel] of Object.entries(selection)){
      assert(sel.picks[dir],name+" has not finished selection for "+dir);
      models[name]=readEpoch(name,sel.picks[dir].epoch);
    }
    for(const i of indices) assert(models.DLinear.y480[i]===models.PatchTST.y480[i] && models.DLinear.y480[i]===models.HiFLARE.y480[i]);
    for(const {name,rows} of late[dir]){
      const sub=rows.filter(i=>!g.active_origin[i]);
      const cell={all:describe(rows,models),withoutActive:describe(sub,models),alerts:{},
        pairedAP48Intervals:{all:intervals(rows,models),withoutActive:intervals(sub,models)}};
      for(const [key,p] of Object.entries(models))cell.alerts[key]=alarm(rows,p.p48,threshold(early[dir],p.p48));
      report[dir][name]=cell;
    }
  }
  return report;
}
let result;
if(mode==="primary")result=checkPrimary();
else {const selection=selectArms();result=mode==="select"?selection:{selection,results:evaluateArms(selection)};}
fs.writeFileSync(output,JSON.stringify(result,null,2)+"\n");
