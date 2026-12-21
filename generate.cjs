// SPDX-License-Identifier: GPL-3.0-only
// Adapted from Dr. Thomas Kippenberg's MintApps Franck-Hertz simulation.
// Source: https://mintapps.org/html/mint-franckhertz.html (retrieved 2026-10-31).
// The original animate() equations and collision rules are extracted unchanged.
// Adaptation: headless stepping, configurable single excitation threshold,
// seeded RNG, detector counting after warm-up, independent voltage runs.
const fs = require('fs');
const path = require('path');
const root = __dirname;
const html = fs.readFileSync(path.join(root, 'mintapps_original.html'), 'utf8');
const start = html.indexOf('function animate()');
const end = html.indexOf('// dimensions of cards', start);
if (start < 0 || end < 0) throw new Error('Unexpected upstream source structure');
const originalFunction = html.slice(start, end);
const instrumented = originalFunction.replace('// calc electric current',
  'if (frame >= burn) detected += numDetected; frame++; // calc electric current');
const factory = new Function('threshold', 'retarding', 'voltage', 'initialSeed', 'burn', 'steps', `
  let seed = initialSeed >>> 0;
  const Math = Object.create(globalThis.Math);
  Math.random = () => { seed = (1664525 * seed + 1013904223) >>> 0; return seed / 4294967296; };
  const dt=0.05, pElastic=0.01, pIgnore=0.2, slowDown=0.5e-8;
  const EHg=threshold, pHgInelastic=0.5, ENe1=16.6, ENe2=18.4, pNeInelastic1=0.015, pNeInelastic2=0.5;
  const e=1.602176634e-19, me=9.1093837e-31;
  const setup={value:1}, UA={value:voltage}, UB={value:retarding}, speed={value:2}, ampereMeter={value:1}, I={value:0};
  const sRunning=1, stateButtons={value:1};
  let electrons=[], collisions=[], measuredI=0, frame=0, detected=0;
  function drawForeground(){collisions=[];}
  function setTimeout(){}
  ${instrumented}
  for(let k=0;k<burn+steps;k++) animate();
  return detected/steps;
`);
function simulate(threshold, retarding, voltage, seed, steps=2000) {
  return factory(threshold, retarding, voltage, seed, 1000, steps);
}
const {Worker,isMainThread,parentPort,workerData}=require('worker_threads');
if (!isMainThread) {
  for (const job of workerData) {
    const u=Array.from({length:171},(_,i)=>i*0.5);
    const y=u.map((v,j)=>simulate(job.threshold,job.retarding,v,(job.seed+j*7919)>>>0));
    if(y.some(v=>!Number.isFinite(v)||v<0||v>1)) throw new Error('Invalid collector fraction');
    parentPort.postMessage({...job,y});
  }
} else if (process.argv.includes('--pilot')) {
  const t=Date.now(), u=Array.from({length:86},(_,i)=>i);
  const y=u.map((v,j)=>simulate(11.5,1,v,20000+j));
  fs.writeFileSync(path.join(root,'pilot.json'),JSON.stringify({u,y,threshold:11.5,retarding:1}));
  console.log(JSON.stringify({seconds:(Date.now()-t)/1000,points:u.length}));
} else {
  const n=144;
  let seed=20261031;
  const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
  const jobs=Array.from({length:n},(_,id)=>({id,threshold:9+5*rand(),retarding:0.6+rand(),seed:Math.floor(rand()*4294967296)}));
  const voltage=Array.from({length:171},(_,i)=>i*0.5);
  const curves=[],t=Date.now();
  const save=()=>fs.writeFileSync(path.join(root,'curves.json'),JSON.stringify({source:'MintApps simplified single-channel adaptation',voltage,burn_frames:1000,measurement_frames:2000,threshold_range:[9,14],curves:[...curves].sort((a,b)=>a.id-b.id)}));
  const tasks=Array.from({length:4},(_,k)=>new Promise((resolve,reject)=>{
    const worker=new Worker(__filename,{workerData:jobs.filter((_,i)=>i%4===k)});
    worker.on('message',curve=>{
      curves.push(curve);
      if(curves.length%12===0){save();console.log(JSON.stringify({completed:curves.length,total:n,seconds:Math.round((Date.now()-t)/1000)}));}
    });
    worker.on('error',reject);
    worker.on('exit',code=>code===0?resolve():reject(new Error('Worker exit '+code)));
  }));
  Promise.all(tasks).then(()=>{
    if(curves.length!==n) throw new Error('Incomplete generation');
    save();
    if(simulate(11.5,1,24,12345)!==simulate(11.5,1,24,12345)) throw new Error('Seed reproducibility failed');
    console.log('Generation complete; seeded repeatability check passed.');
  }).catch(err=>{console.error(err);process.exitCode=1;});
}
