import React, { useState, useRef, useEffect } from 'react';
import Plotly from 'plotly.js-dist';
import axios from 'axios';

// ─────────────────────────────────────────────────────────────────────────────
// ⚔️ Battle Mode — All 4 algorithms race on the SAME data simultaneously
//
// 4 mini 3D plots render side by side (2×2 grid)
// Live leaderboard shows accuracy bars filling up like a race
// Winner gets 🏆 crown + animation
// ─────────────────────────────────────────────────────────────────────────────

const ALGO_META = {
  'decision-tree':       { label:'🌳 Decision Tree',        color:'#9C27B0', light:'#f3e5f5' },
  'logistic-regression': { label:'🎯 Logistic Regression',  color:'#1565C0', light:'#e3f2fd' },
  'knn':                 { label:'👥 KNN',                  color:'#E65100', light:'#fff3e0' },
  'linear-regression':   { label:'📈 Linear Regression',    color:'#2E7D32', light:'#e8f5e9' },
};
const ALGO_KEYS = ['decision-tree','logistic-regression','knn','linear-regression'];

function BattleMode() {
  const plotRefs  = useRef({});                  // keyed by algo
  const [data,    setData]       = useState(null);
  const [nSamples,setNSamples]   = useState(150);
  const [noise,   setNoise]      = useState(0.1);
  const [results, setResults]    = useState({});  // keyed by algo
  const [ranked,  setRanked]     = useState([]);
  const [status,  setStatus]     = useState('idle'); // idle | loading | racing | done
  const [msg,     setMsg]        = useState('');
  const [raceProgress, setRaceProgress] = useState({}); // animated bars
  const [winner,  setWinner]     = useState(null);

  // ── Generate data ─────────────────────────────────────────
  const generateData = async () => {
    setStatus('loading'); setResults({}); setRanked([]); setWinner(null);
    setRaceProgress({}); setMsg('');
    try {
      const resp = await axios.post('http://localhost:5000/api/generate-data',
        { data_type:'classification', n_samples:nSamples, noise });
      if (resp.data.success) {
        setData(resp.data);
        setMsg(`✅ ${nSamples} samples ready — hit ⚔️ Start Battle!`);
        setStatus('ready');
        // Clear all plots
        ALGO_KEYS.forEach(a => {
          if (plotRefs.current[a]) renderEmpty(a, plotRefs.current[a]);
        });
      } else { setMsg(`❌ ${resp.data.error}`); setStatus('idle'); }
    } catch { setMsg('❌ Backend unreachable.'); setStatus('idle'); }
  };

  // ── Start battle — call /api/battle ──────────────────────
  const startBattle = async () => {
    if (!data) return;
    setStatus('racing'); setResults({}); setRanked([]); setWinner(null);
    setMsg('⚔️ Battle in progress — may the best algorithm win!');
    setRaceProgress(Object.fromEntries(ALGO_KEYS.map(a=>[a,0])));

    // Animate bar placeholders while waiting
    const interval = setInterval(() => {
      setRaceProgress(prev => Object.fromEntries(
        ALGO_KEYS.map(a=>[a, Math.min((prev[a]||0)+Math.random()*3, 40)])
      ));
    }, 80);

    try {
      const resp = await axios.post('http://localhost:5000/api/battle', {
        X: data.X, y: data.y, learning_rate:0.01, epochs:100
      });
      clearInterval(interval);

      if (resp.data.success) {
        const r = resp.data.results;
        const rk = resp.data.ranked;

        // Animate bars to final values over 800ms
        const targets = Object.fromEntries(ALGO_KEYS.map(a=>[a, (r[a]?.accuracy||0)*100]));
        let step=0; const steps=30;
        const anim = setInterval(() => {
          step++;
          const frac = step/steps;
          setRaceProgress(Object.fromEntries(
            ALGO_KEYS.map(a=>[a, (targets[a]||0)*frac])
          ));
          if (step>=steps) {
            clearInterval(anim);
            setRaceProgress(targets);
            setResults(r);
            setRanked(rk);
            setWinner(rk[0]);
            setStatus('done');
            setMsg(`🏆 ${ALGO_META[rk[0]].label} wins with ${(r[rk[0]].accuracy*100).toFixed(1)}% accuracy!`);
            // Render all 4 plots
            ALGO_KEYS.forEach(a => {
              if (plotRefs.current[a]) render3D(a, plotRefs.current[a], data, r[a]);
            });
          }
        }, 800/steps);
      } else {
        clearInterval(interval);
        setMsg(`❌ ${resp.data.error}`); setStatus('ready');
      }
    } catch {
      clearInterval(interval);
      setMsg('❌ Battle failed. Check backend.'); setStatus('ready');
    }
  };

  // ── Render helpers ────────────────────────────────────────
  const renderEmpty = (algo, el) => {
    const meta = ALGO_META[algo];
    Plotly.react(el, [], {
      title:{text:`${meta.label} · Waiting...`,font:{size:11,color:'#aaa',family:'monospace'}},
      scene:{
        xaxis:{backgroundcolor:'#f8f9fa',showbackground:true,title:{text:'F1',font:{size:9}}},
        yaxis:{backgroundcolor:'#f8f9fa',showbackground:true,title:{text:'F2',font:{size:9}}},
        zaxis:{backgroundcolor:'#f0f0f0',showbackground:true,title:{text:'Class',font:{size:9}}},
        camera:{eye:{x:1.5,y:1.5,z:1.0}},aspectratio:{x:1,y:1,z:0.6},
      },
      margin:{l:0,r:0,t:36,b:0},paper_bgcolor:'#fafafa',
      annotations:[{text:'Waiting for battle...',x:0.5,y:0.5,xref:'paper',yref:'paper',
        showarrow:false,font:{size:13,color:'#bbb'}}],
    }, {responsive:true,displayModeBar:false,displaylogo:false});
  };

  const render3D = (algo, el, d, r) => {
    if (!el || !r) return;
    const meta = ALGO_META[algo];
    const c0x=[],c0y=[],c0z=[], c1x=[],c1y=[],c1z=[], wx=[],wy=[],wz=[];
    d.X.forEach((pt,i) => {
      const actual = Math.round(d.y[i]);
      const pred   = r.predictions?.[i];
      const wrong  = pred !== undefined && pred !== actual;
      if (wrong)        { wx.push(pt[0]);wy.push(pt[1]);wz.push(actual); }
      else if (actual===0){ c0x.push(pt[0]);c0y.push(pt[1]);c0z.push(0); }
      else                { c1x.push(pt[0]);c1y.push(pt[1]);c1z.push(1); }
    });

    const traces = [
      { type:'scatter3d',mode:'markers',name:'Class 0',x:c0x,y:c0y,z:c0z,
        marker:{size:4,color:'#F44336',opacity:0.8},showlegend:false },
      { type:'scatter3d',mode:'markers',name:'Class 1',x:c1x,y:c1y,z:c1z,
        marker:{size:4,color:'#4CAF50',opacity:0.8},showlegend:false },
    ];
    if (wx.length>0) traces.push({
      type:'scatter3d',mode:'markers',name:'Wrong',x:wx,y:wy,z:wz,
      marker:{size:8,color:'#FF9800',symbol:'cross',opacity:1},showlegend:false
    });
    if (r?.boundary_surface) {
      const s=r.boundary_surface;
      traces.push({type:'surface',x:s.x1,y:s.x2,z:s.z,
        colorscale:[[0,'rgba(244,67,54,0.3)'],[0.5,'rgba(255,255,255,0.7)'],[1,'rgba(76,175,80,0.3)']],
        opacity:0.5,showscale:false,showlegend:false
      });
    }

    const acc = (r.accuracy*100).toFixed(1);
    const isWin = r.accuracy === Math.max(...ALGO_KEYS.map(a=>results[a]?.accuracy||0));

    Plotly.react(el, traces, {
      title:{
        text:`${isWin?'🏆 ':''}${meta.label}  ${acc}%`,
        font:{size:11,color:isWin?'#E65100':meta.color,family:'monospace',bold:isWin}
      },
      scene:{
        xaxis:{backgroundcolor:'#f8f9fa',showbackground:true,title:{text:'F1',font:{size:8}}},
        yaxis:{backgroundcolor:'#f8f9fa',showbackground:true,title:{text:'F2',font:{size:8}}},
        zaxis:{backgroundcolor:'#f0f0f0',showbackground:true,title:{text:'Class',font:{size:8}},tickvals:[0,1]},
        camera:{eye:{x:1.5,y:1.5,z:1.0}},aspectratio:{x:1,y:1,z:0.6},
      },
      margin:{l:0,r:0,t:36,b:0},paper_bgcolor:isWin?'#fff8e1':'#fafafa',
      legend:{showlegend:false},
    }, {responsive:true,displayModeBar:false,displaylogo:false});
  };

  useEffect(()=>{ ALGO_KEYS.forEach(a=>{ if(plotRefs.current[a]) renderEmpty(a,plotRefs.current[a]); }); },[]);

  return (
    <div style={{padding:'0 16px 24px'}}>

      {/* Header */}
      <div style={{background:'linear-gradient(135deg,#e65100,#f57c00)',borderRadius:'12px',padding:'20px 24px',marginBottom:'20px',color:'#fff'}}>
        <h2 style={{margin:0,fontSize:'1.4em'}}>⚔️ Algorithm Battle Mode</h2>
        <p style={{margin:'6px 0 0',opacity:0.9,fontSize:'0.9em'}}>
          Same data. 4 algorithms. One winner. Generate your dataset then fire all 4 algorithms simultaneously.
          Watch them race — 4 live 3D plots + a leaderboard. The best algorithm wins the 🏆 crown.
        </p>
      </div>

      {/* Controls */}
      <div className="card" style={{padding:'16px',marginBottom:'16px'}}>
        <div style={{display:'flex',gap:'20px',alignItems:'flex-end',flexWrap:'wrap'}}>
          <div style={{flex:1,minWidth:'180px'}}>
            <label style={{fontSize:'0.85em',display:'block',marginBottom:'4px'}}>Samples: <strong>{nSamples}</strong></label>
            <input type="range" min="50" max="400" value={nSamples}
              onChange={e=>{setNSamples(+e.target.value);setData(null);setStatus('idle');}}
              style={{width:'100%'}} />
          </div>
          <div style={{flex:1,minWidth:'180px'}}>
            <label style={{fontSize:'0.85em',display:'block',marginBottom:'4px'}}>Noise: <strong>{(noise*100).toFixed(0)}%</strong></label>
            <input type="range" min="0" max="0.5" step="0.01" value={noise}
              onChange={e=>{setNoise(+e.target.value);setData(null);setStatus('idle');}}
              style={{width:'100%'}} />
          </div>
          <div style={{display:'flex',gap:'8px'}}>
            <button onClick={generateData} disabled={status==='loading'||status==='racing'} style={{
              padding:'10px 18px',background:'linear-gradient(135deg,#42a5f5,#1565c0)',
              color:'#fff',border:'none',borderRadius:'8px',fontWeight:'bold',
              fontSize:'0.9em',cursor:'pointer',
              opacity:(status==='loading'||status==='racing')?0.6:1,
            }}>
              {status==='loading'?'⏳ Generating...':'🎲 Generate Data'}
            </button>
            <button onClick={startBattle} disabled={!data||status==='loading'||status==='racing'} style={{
              padding:'10px 18px',
              background:data&&status!=='racing'&&status!=='loading'
                ?'linear-gradient(135deg,#e65100,#f57c00)':'#ccc',
              color:'#fff',border:'none',borderRadius:'8px',fontWeight:'bold',
              fontSize:'0.9em',cursor:data&&status!=='racing'&&status!=='loading'?'pointer':'not-allowed',
            }}>
              {status==='racing'?'⚔️ Battle in progress...':'⚔️ Start Battle!'}
            </button>
          </div>
        </div>

        {msg && <div style={{
          marginTop:'12px',padding:'10px',borderRadius:'8px',fontSize:'0.88em',
          background:msg.startsWith('🏆')?'#fff8e1':msg.startsWith('✅')?'#e8f5e9':msg.startsWith('⚔️')?'#fff3e0':'#ffebee',
          color:msg.startsWith('🏆')?'#e65100':msg.startsWith('✅')?'#2e7d32':msg.startsWith('⚔️')?'#e65100':'#c62828',
          border:`1px solid ${msg.startsWith('🏆')?'#ffcc80':msg.startsWith('✅')?'#c8e6c9':msg.startsWith('⚔️')?'#ffcc80':'#ffcdd2'}`
        }}><strong>{msg}</strong></div>}
      </div>

      {/* Leaderboard */}
      <div className="card" style={{padding:'16px',marginBottom:'16px'}}>
        <h3 style={{margin:'0 0 14px'}}>🏆 Live Leaderboard</h3>
        <div style={{display:'flex',flexDirection:'column',gap:'10px'}}>
          {(status==='done' ? ranked : ALGO_KEYS).map((algo, i) => {
            const meta    = ALGO_META[algo];
            const acc     = raceProgress[algo] || 0;
            const final   = results[algo]?.accuracy;
            const isWin   = status==='done' && i===0;
            const medals  = ['🥇','🥈','🥉','4️⃣'];
            return (
              <div key={algo} style={{
                background: isWin ? '#fff8e1' : '#fafafa',
                border: `2px solid ${isWin ? '#ffb300' : '#e0e0e0'}`,
                borderRadius:'10px', padding:'10px 14px',
                transform: isWin ? 'scale(1.01)' : 'none',
                transition:'all 0.3s',
              }}>
                <div style={{display:'flex',alignItems:'center',gap:'10px',marginBottom:'6px'}}>
                  <span style={{fontSize:'1.1em'}}>{medals[i]||'  '}</span>
                  <span style={{fontWeight:'bold',fontSize:'0.92em',color:meta.color,flex:1}}>{meta.label}</span>
                  <span style={{fontWeight:'bold',fontSize:'0.95em',color: isWin?'#e65100':meta.color}}>
                    {final !== undefined ? `${(final*100).toFixed(1)}%` : `${acc.toFixed(1)}%`}
                  </span>
                  {isWin && <span style={{fontSize:'1.2em'}}>👑</span>}
                </div>
                {/* Race bar */}
                <div style={{background:'#e0e0e0',borderRadius:'6px',height:'10px',overflow:'hidden'}}>
                  <div style={{
                    width:`${Math.min(acc,100)}%`, height:'100%',
                    background: isWin
                      ? 'linear-gradient(90deg,#ffd700,#ff9800)'
                      : `linear-gradient(90deg,${meta.color}aa,${meta.color})`,
                    borderRadius:'6px', transition:'width 0.05s linear',
                  }}/>
                </div>
                {/* Extra stats after done */}
                {status==='done' && results[algo] && (
                  <div style={{display:'flex',gap:'8px',marginTop:'6px',flexWrap:'wrap'}}>
                    {results[algo].tree_depth!==undefined && <span style={{fontSize:'0.78em',background:meta.light,color:meta.color,padding:'2px 8px',borderRadius:'10px'}}>Depth {results[algo].tree_depth}</span>}
                    {results[algo].n_neighbors_used!==undefined && <span style={{fontSize:'0.78em',background:meta.light,color:meta.color,padding:'2px 8px',borderRadius:'10px'}}>K={results[algo].n_neighbors_used}</span>}
                    {results[algo].r2_score!==undefined && <span style={{fontSize:'0.78em',background:meta.light,color:meta.color,padding:'2px 8px',borderRadius:'10px'}}>R²={results[algo].r2_score.toFixed(3)}</span>}
                    <span style={{fontSize:'0.78em',background:'#fce4ec',color:'#c62828',padding:'2px 8px',borderRadius:'10px'}}>
                      ❌ {results[algo].predictions?.filter((p,i)=>p!==Math.round(data.y[i])).length||0} wrong
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Insight after battle */}
        {status==='done' && ranked.length>0 && (
          <div style={{marginTop:'14px',background:'#e8f5e9',borderRadius:'8px',padding:'12px',fontSize:'0.85em',color:'#2e7d32',lineHeight:1.7}}>
            <strong>🧠 What does this tell you?</strong><br/>
            {winner==='decision-tree' && 'The Decision Tree won — the data has clear rectangular boundaries that trees split well.'}
            {winner==='logistic-regression' && 'Logistic Regression won — the classes are nearly linearly separable (a flat plane divides them cleanly).'}
            {winner==='knn' && 'KNN won — the data has complex, curved, or irregular boundaries that neighbour-voting handles best.'}
            {winner==='linear-regression' && 'Linear Regression won (unexpected!) — try increasing noise or sample count for a fairer test.'}
            {' '}
            Try changing the noise level and re-battling to see how the winner changes!
          </div>
        )}
      </div>

      {/* 4 mini 3D plots — 2×2 grid */}
      <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'16px'}}>
        {ALGO_KEYS.map(algo => {
          const meta  = ALGO_META[algo];
          const r     = results[algo];
          const isWin = status==='done' && ranked[0]===algo;
          return (
            <div key={algo} className="card" style={{
              padding:'12px',
              border:`2px solid ${isWin?'#ffb300':'#e0e0e0'}`,
              background: isWin?'#fffde7':'#fff',
              transition:'all 0.3s',
            }}>
              <div style={{display:'flex',alignItems:'center',gap:'8px',marginBottom:'8px'}}>
                <span style={{fontWeight:'bold',fontSize:'0.88em',color:meta.color,flex:1}}>{meta.label}</span>
                {isWin && <span style={{background:'#ffd700',borderRadius:'20px',padding:'2px 10px',fontSize:'0.8em',fontWeight:'bold',color:'#5d4037'}}>🏆 WINNER</span>}
                {r && !isWin && <span style={{background:meta.light,borderRadius:'20px',padding:'2px 10px',fontSize:'0.8em',fontWeight:'bold',color:meta.color}}>
                  {(r.accuracy*100).toFixed(1)}%
                </span>}
              </div>
              <div
                ref={el=>{ if(el) plotRefs.current[algo]=el; }}
                style={{width:'100%',height:'320px',borderRadius:'6px',border:'1px solid #e0e0e0'}}
              />
            </div>
          );
        })}
      </div>

      {/* Comparison table after done */}
      {status==='done' && (
        <div className="card" style={{padding:'16px',marginTop:'16px'}}>
          <h3 style={{margin:'0 0 12px'}}>📊 Head-to-Head Comparison</h3>
          <table style={{width:'100%',borderCollapse:'collapse',fontSize:'0.88em'}}>
            <thead>
              <tr style={{background:'#1565c0',color:'#fff'}}>
                <th style={{padding:'10px',textAlign:'left',borderRadius:'8px 0 0 0'}}>Algorithm</th>
                <th style={{padding:'10px',textAlign:'center'}}>Accuracy</th>
                <th style={{padding:'10px',textAlign:'center'}}>Wrong Predictions</th>
                <th style={{padding:'10px',textAlign:'center'}}>Boundary Type</th>
                <th style={{padding:'10px',textAlign:'center',borderRadius:'0 8px 0 0'}}>Rank</th>
              </tr>
            </thead>
            <tbody>
              {ALGO_KEYS.map((a,i) => {
                const r   = results[a];
                const rk  = ranked.indexOf(a)+1;
                const wrong = r?.predictions?.filter((p,idx)=>p!==Math.round(data.y[idx])).length||0;
                const bTypes = {'decision-tree':'Rectangular steps','logistic-regression':'Flat plane','knn':'Organic curves','linear-regression':'Linear (approx)'};
                const medals = {1:'🥇',2:'🥈',3:'🥉',4:'4️⃣'};
                return (
                  <tr key={a} style={{background:rk===1?'#fff8e1':i%2===0?'#fafafa':'#fff'}}>
                    <td style={{padding:'9px 10px',fontWeight:'bold',color:ALGO_META[a].color}}>{ALGO_META[a].label}</td>
                    <td style={{padding:'9px 10px',textAlign:'center',fontWeight:'bold'}}>{r?(r.accuracy*100).toFixed(1)+'%':'—'}</td>
                    <td style={{padding:'9px 10px',textAlign:'center',color:wrong>0?'#c62828':'#2e7d32',fontWeight:'bold'}}>{wrong}</td>
                    <td style={{padding:'9px 10px',textAlign:'center',color:'#666'}}>{bTypes[a]}</td>
                    <td style={{padding:'9px 10px',textAlign:'center',fontSize:'1.1em'}}>{medals[rk]||rk}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default BattleMode;