import React, { useRef, useState, useEffect, useCallback } from 'react';
import Plotly from 'plotly.js-dist';
import axios from 'axios';

// ─────────────────────────────────────────────────────────────────────────────
// ✏️ DrawCanvas — Let users paint their own training data, then train on it
//
// LEFT CLICK  = paint Class 0 dots (red)
// RIGHT CLICK = paint Class 1 dots (green)
// Then pick any algorithm and hit Train — see the boundary adapt to YOUR drawing
// ─────────────────────────────────────────────────────────────────────────────

const CANVAS_W = 500;
const CANVAS_H = 400;
const DOT_RADIUS = 7;

function DrawCanvas() {
  const canvasRef   = useRef(null);
  const plotRef     = useRef(null);
  const animRef     = useRef(null);
  const [dots, setDots]           = useState([]);          // [{x,y,cls}]
  const [algorithm, setAlgorithm] = useState('decision-tree');
  const [isTraining, setIsTraining] = useState(false);
  const [results, setResults]     = useState(null);
  const [msg, setMsg]             = useState('');
  const [activeClass, setActiveClass] = useState(0);       // 0 or 1 (for mobile)
  const [isAnimating, setIsAnimating] = useState(false);
  const [showSurface, setShowSurface] = useState(true);

  // ── Draw dots on canvas ───────────────────────────────────
  const redrawCanvas = useCallback((allDots) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    // Grid background
    ctx.strokeStyle = '#e0e0e0';
    ctx.lineWidth = 1;
    for (let x = 0; x <= CANVAS_W; x += 50) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,CANVAS_H); ctx.stroke(); }
    for (let y = 0; y <= CANVAS_H; y += 40) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(CANVAS_W,y); ctx.stroke(); }

    // Axis labels
    ctx.fillStyle = '#999'; ctx.font = '11px Arial';
    ctx.fillText('Feature 1 →', CANVAS_W - 70, CANVAS_H - 6);
    ctx.save(); ctx.rotate(-Math.PI/2);
    ctx.fillText('Feature 2 →', -CANVAS_H + 6, 14);
    ctx.restore();

    // Dots
    allDots.forEach(d => {
      ctx.beginPath();
      ctx.arc(d.x, d.y, DOT_RADIUS, 0, 2*Math.PI);
      ctx.fillStyle = d.cls === 0 ? '#F44336' : '#4CAF50';
      ctx.fill();
      ctx.strokeStyle = d.cls === 0 ? '#B71C1C' : '#1B5E20';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // Count label
    const c0 = allDots.filter(d=>d.cls===0).length;
    const c1 = allDots.filter(d=>d.cls===1).length;
    ctx.fillStyle = '#333'; ctx.font = 'bold 12px Arial';
    ctx.fillText(`🔴 Class 0: ${c0}   🟢 Class 1: ${c1}`, 8, 18);
  }, []);

  useEffect(() => { redrawCanvas(dots); }, [dots, redrawCanvas]);

  // ── Canvas click handler ──────────────────────────────────
  const handleCanvasClick = useCallback((e) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    const rect   = canvas.getBoundingClientRect();
    const scaleX = CANVAS_W / rect.width;
    const scaleY = CANVAS_H / rect.height;
    const cx     = (e.clientX - rect.left) * scaleX;
    const cy     = (e.clientY - rect.top)  * scaleY;
    // left = activeClass, right = opposite
    const cls = e.button === 2 ? 1 : activeClass;
    setDots(prev => [...prev, { x: cx, y: cy, cls }]);
    setResults(null);
    setMsg('');
  }, [activeClass]);

  // Prevent context menu
  const handleContextMenu = (e) => e.preventDefault();

  // ── Touch support (mobile) ────────────────────────────────
  const handleTouch = useCallback((e) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    const rect   = canvas.getBoundingClientRect();
    const scaleX = CANVAS_W / rect.width;
    const scaleY = CANVAS_H / rect.height;
    const t      = e.touches[0];
    const cx     = (t.clientX - rect.left) * scaleX;
    const cy     = (t.clientY - rect.top)  * scaleY;
    setDots(prev => [...prev, { x: cx, y: cy, cls: activeClass }]);
    setResults(null);
  }, [activeClass]);

  // ── Convert canvas coords → normalised ML features ────────
  const dotsToXY = (allDots) => {
    const X = allDots.map(d => [
      (d.x / CANVAS_W) * 6 - 3,          // Feature 1: -3 to 3
      -((d.y / CANVAS_H) * 6 - 3),       // Feature 2: flipped (top=high)
    ]);
    const y = allDots.map(d => d.cls);
    return { X, y };
  };

  // ── Train on drawn data ───────────────────────────────────
  const trainModel = async () => {
    const c0 = dots.filter(d=>d.cls===0).length;
    const c1 = dots.filter(d=>d.cls===1).length;
    if (c0 < 3 || c1 < 3) {
      setMsg('⚠️ Need at least 3 dots of each class. Keep drawing!'); return;
    }
    setIsTraining(true); setMsg(''); setResults(null);
    try {
      const { X, y } = dotsToXY(dots);
      const resp = await axios.post('http://localhost:5000/api/train-model', {
        X, y, algorithm, learning_rate: 0.01, epochs: 100
      });
      if (resp.data.success) {
        setResults(resp.data.results);
        const acc = resp.data.results.accuracy;
        setMsg(`✅ Trained! Accuracy: ${(acc*100).toFixed(1)}% on your drawing`);
        render3D(dots, resp.data.results);
      } else {
        setMsg(`❌ ${resp.data.error}`);
      }
    } catch {
      setMsg('❌ Backend unreachable. Make sure Flask is running on port 5000.');
    }
    setIsTraining(false);
  };

  // ── 3D Plotly render ──────────────────────────────────────
  const render3D = (allDots, r) => {
    if (!plotRef.current) return;
    const { X } = dotsToXY(allDots);
    const traces = [];

    // Separate by class
    const c0x=[],c0y=[],c0z=[], c1x=[],c1y=[],c1z=[];
    allDots.forEach((d,i) => {
      const pred = r?.predictions?.[i];
      const isWrong = pred !== undefined && pred !== d.cls;
      if (d.cls===0) { c0x.push(X[i][0]); c0y.push(X[i][1]); c0z.push(0); }
      else           { c1x.push(X[i][0]); c1y.push(X[i][1]); c1z.push(1); }
    });

    traces.push({ type:'scatter3d', mode:'markers', name:'Class 0 (your red dots)',
      x:c0x,y:c0y,z:c0z,
      marker:{size:7,color:'#F44336',opacity:0.9,line:{color:'#B71C1C',width:1}},
      hovertemplate:'F1:%{x:.2f} F2:%{y:.2f}<extra>Class 0</extra>' });

    traces.push({ type:'scatter3d', mode:'markers', name:'Class 1 (your green dots)',
      x:c1x,y:c1y,z:c1z,
      marker:{size:7,color:'#4CAF50',opacity:0.9,line:{color:'#1B5E20',width:1}},
      hovertemplate:'F1:%{x:.2f} F2:%{y:.2f}<extra>Class 1</extra>' });

    // Wrong predictions
    const wx=[],wy=[],wz=[];
    allDots.forEach((d,i) => {
      const pred = r?.predictions?.[i];
      if (pred !== undefined && pred !== d.cls) {
        wx.push(X[i][0]); wy.push(X[i][1]); wz.push(d.cls);
      }
    });
    if (wx.length>0) traces.push({
      type:'scatter3d',mode:'markers',name:`❌ Wrong (${wx.length})`,
      x:wx,y:wy,z:wz,
      marker:{size:11,color:'#FF9800',symbol:'cross',opacity:1,line:{color:'#E65100',width:2}}
    });

    // Decision surface
    if (r?.boundary_surface && showSurface) {
      const s = r.boundary_surface;
      traces.push({ type:'surface', name:'Decision Boundary', x:s.x1,y:s.x2,z:s.z,
        colorscale:[[0,'rgba(244,67,54,0.35)'],[0.5,'rgba(255,255,255,0.8)'],[1,'rgba(76,175,80,0.35)']],
        opacity:0.55, showscale:true,
        colorbar:{title:{text:'P(Class=1)',side:'right'},thickness:12,len:0.45,x:1.02},
        hovertemplate:'F1:%{x:.2f} F2:%{y:.2f} P(1):%{z:.2f}<extra>Boundary</extra>'
      });
    }

    const acc = r?.accuracy;
    Plotly.react(plotRef.current, traces, {
      title:{ text: acc
        ? `✅ Accuracy: ${(acc*100).toFixed(1)}% · Your Hand-Drawn Data`
        : '✏️ Your Hand-Drawn Data in 3D',
        font:{size:12,color:acc?'#2e7d32':'#333',family:'monospace'}},
      scene:{
        xaxis:{title:{text:'Feature 1',font:{size:10}},backgroundcolor:'#f8f9fa',gridcolor:'#ddd',showbackground:true},
        yaxis:{title:{text:'Feature 2',font:{size:10}},backgroundcolor:'#f8f9fa',gridcolor:'#ddd',showbackground:true},
        zaxis:{title:{text:'Class',font:{size:10}},backgroundcolor:'#f0f0f0',gridcolor:'#ccc',showbackground:true,tickvals:[0,1]},
        camera:{eye:{x:1.5,y:1.5,z:1.0}},
        aspectratio:{x:1,y:1,z:0.6},
      },
      legend:{x:0,y:1,bgcolor:'rgba(255,255,255,0.85)',bordercolor:'#ccc',borderwidth:1},
      margin:{l:0,r:0,t:40,b:0}, paper_bgcolor:'#fafafa',
    }, { responsive:true, displayModeBar:true, displaylogo:false });
  };

  // Auto rotate
  const startRotation = () => {
    if (!plotRef.current || isAnimating) return;
    setIsAnimating(true);
    let angle=0;
    const go = () => {
      angle+=0.7;
      const rad=(angle*Math.PI)/180;
      Plotly.relayout(plotRef.current,{'scene.camera.eye':{x:1.8*Math.cos(rad),y:1.8*Math.sin(rad),z:1.0}});
      animRef.current=requestAnimationFrame(go);
    };
    animRef.current=requestAnimationFrame(go);
  };
  const stopRotation = () => { cancelAnimationFrame(animRef.current); animRef.current=null; setIsAnimating(false); };
  const resetCamera  = () => { stopRotation(); if(plotRef.current) Plotly.relayout(plotRef.current,{'scene.camera':{eye:{x:1.5,y:1.5,z:1.0}}}); };
  useEffect(()=>()=>{if(animRef.current)cancelAnimationFrame(animRef.current);},[]);

  const c0count = dots.filter(d=>d.cls===0).length;
  const c1count = dots.filter(d=>d.cls===1).length;
  const canTrain = c0count>=3 && c1count>=3;

  return (
    <div style={{padding:'0 16px 24px'}}>

      {/* Header */}
      <div style={{background:'linear-gradient(135deg,#667eea,#764ba2)',borderRadius:'12px',padding:'20px 24px',marginBottom:'20px',color:'#fff'}}>
        <h2 style={{margin:0,fontSize:'1.4em'}}>✏️ Draw Your Own Dataset</h2>
        <p style={{margin:'6px 0 0',opacity:0.9,fontSize:'0.9em'}}>
          Paint your training data directly on the canvas — then watch the ML model learn YOUR pattern in 3D.
          No pre-made data, no limits. Draw spirals, circles, overlapping blobs — anything!
        </p>
      </div>

      <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'20px',alignItems:'start'}}>

        {/* LEFT — Canvas */}
        <div className="card" style={{padding:'16px'}}>
          <h3 style={{marginTop:0}}>🖌️ Paint Your Data</h3>

          {/* Class selector (mobile-friendly) */}
          <div style={{display:'flex',gap:'8px',marginBottom:'10px',flexWrap:'wrap'}}>
            <span style={{fontSize:'0.85em',color:'#555',alignSelf:'center'}}>Painting:</span>
            <button onClick={()=>setActiveClass(0)} style={{
              background: activeClass===0 ? '#F44336' : '#eee',
              color: activeClass===0 ? '#fff' : '#333',
              border:'none',borderRadius:'20px',padding:'5px 14px',cursor:'pointer',fontWeight:'bold',fontSize:'0.85em'
            }}>🔴 Class 0</button>
            <button onClick={()=>setActiveClass(1)} style={{
              background: activeClass===1 ? '#4CAF50' : '#eee',
              color: activeClass===1 ? '#fff' : '#333',
              border:'none',borderRadius:'20px',padding:'5px 14px',cursor:'pointer',fontWeight:'bold',fontSize:'0.85em'
            }}>🟢 Class 1</button>
            <span style={{fontSize:'0.78em',color:'#aaa',alignSelf:'center'}}>or right-click for Class 1</span>
          </div>

          {/* The canvas */}
          <canvas
            ref={canvasRef}
            width={CANVAS_W}
            height={CANVAS_H}
            onMouseDown={handleCanvasClick}
            onContextMenu={handleContextMenu}
            onTouchStart={handleTouch}
            style={{
              width:'100%', border:'2px solid #e0e0e0', borderRadius:'8px',
              cursor:'crosshair', background:'#fafafa', display:'block',
              boxShadow:'inset 0 2px 6px rgba(0,0,0,0.05)'
            }}
          />
          <p style={{fontSize:'0.78em',color:'#999',margin:'6px 0 0',textAlign:'center'}}>
            Left-click = active class · Right-click = Class 1 · Touch = active class
          </p>

          {/* Controls row */}
          <div style={{display:'flex',gap:'8px',marginTop:'12px',flexWrap:'wrap'}}>
            <button onClick={()=>{setDots([]); setResults(null); setMsg('');}}
              style={{background:'#ef5350',color:'#fff',border:'none',borderRadius:'8px',padding:'7px 14px',cursor:'pointer',fontSize:'0.85em',fontWeight:'bold'}}>
              🗑️ Clear All
            </button>
            <button onClick={()=>{
              const last = [...dots]; last.pop(); setDots(last); setResults(null);
            }} disabled={dots.length===0}
              style={{background:'#ff9800',color:'#fff',border:'none',borderRadius:'8px',padding:'7px 14px',cursor:'pointer',fontSize:'0.85em',fontWeight:'bold',opacity:dots.length===0?0.5:1}}>
              ↩️ Undo
            </button>
            {/* Algorithm picker */}
            <select value={algorithm} onChange={e=>{setAlgorithm(e.target.value);setResults(null);}}
              style={{padding:'7px 10px',borderRadius:'8px',border:'1px solid #ccc',fontSize:'0.85em',flexGrow:1}}>
              <option value="decision-tree">🌳 Decision Tree</option>
              <option value="logistic-regression">🎯 Logistic Regression</option>
              <option value="knn">👥 KNN</option>
            </select>
          </div>

          {/* Train button */}
          <button onClick={trainModel} disabled={!canTrain || isTraining} style={{
            width:'100%', marginTop:'10px', padding:'12px',
            background: canTrain && !isTraining
              ? 'linear-gradient(135deg,#667eea,#764ba2)'
              : '#ccc',
            color:'#fff',border:'none',borderRadius:'8px',fontSize:'1em',
            fontWeight:'bold',cursor:canTrain&&!isTraining?'pointer':'not-allowed',
          }}>
            {isTraining ? '⏳ Training on your drawing...' : canTrain ? '🚀 Train Model on My Drawing!' : `Need ${Math.max(0,3-c0count)} more 🔴 and ${Math.max(0,3-c1count)} more 🟢`}
          </button>

          {/* Dot count pills */}
          <div style={{display:'flex',gap:'8px',marginTop:'8px'}}>
            <span style={{background:'#ffebee',color:'#c62828',borderRadius:'20px',padding:'3px 10px',fontSize:'0.82em',fontWeight:'bold'}}>
              🔴 {c0count} dots
            </span>
            <span style={{background:'#e8f5e9',color:'#2e7d32',borderRadius:'20px',padding:'3px 10px',fontSize:'0.82em',fontWeight:'bold'}}>
              🟢 {c1count} dots
            </span>
            {results && <span style={{background:'#e8f5e9',color:'#2e7d32',borderRadius:'20px',padding:'3px 10px',fontSize:'0.82em',fontWeight:'bold'}}>
              🎯 {(results.accuracy*100).toFixed(1)}%
            </span>}
          </div>

          {msg && <div style={{
            marginTop:'10px',padding:'10px',borderRadius:'8px',fontSize:'0.88em',
            background: msg.startsWith('✅') ? '#e8f5e9' : '#fff3e0',
            color:       msg.startsWith('✅') ? '#2e7d32' : '#e65100',
            border:`1px solid ${msg.startsWith('✅') ? '#c8e6c9' : '#ffcc80'}`
          }}>{msg}</div>}

          {/* Tips */}
          <div style={{marginTop:'14px',background:'#e3f2fd',borderRadius:'8px',padding:'10px 12px',fontSize:'0.82em',color:'#1565C0'}}>
            <strong>💡 Try these experiments:</strong>
            <ul style={{margin:'6px 0 0',paddingLeft:'18px',lineHeight:1.7}}>
              <li>Draw a circle of 🔴 surrounded by 🟢 — watch KNN handle it!</li>
              <li>Draw two perfectly separated groups — all algorithms win</li>
              <li>Draw completely mixed/overlapping — see accuracy drop</li>
              <li>Draw an XOR pattern (diagonal opposites) — Logistic Regression fails!</li>
            </ul>
          </div>
        </div>

        {/* RIGHT — 3D Plot */}
        <div className="card" style={{padding:'16px'}}>
          <h3 style={{marginTop:0}}>📊 3D Result</h3>

          {results && (
            <div style={{display:'flex',gap:'8px',marginBottom:'8px',flexWrap:'wrap'}}>
              <span style={{background:'#e8f5e9',padding:'5px 12px',borderRadius:'20px',border:'1px solid #4CAF50',fontSize:'0.85em'}}>
                🎯 Accuracy: <strong>{(results.accuracy*100).toFixed(1)}%</strong>
              </span>
              {results.tree_depth !== undefined && <span style={{background:'#f3e5f5',padding:'5px 12px',borderRadius:'20px',border:'1px solid #9C27B0',fontSize:'0.85em'}}>
                🌳 Depth: <strong>{results.tree_depth}</strong>
              </span>}
              {results.n_neighbors_used !== undefined && <span style={{background:'#fff3e0',padding:'5px 12px',borderRadius:'20px',border:'1px solid #FF9800',fontSize:'0.85em'}}>
                👥 K: <strong>{results.n_neighbors_used}</strong>
              </span>}
            </div>
          )}

          {/* 3D controls */}
          <div style={{display:'flex',gap:'6px',marginBottom:'8px',flexWrap:'wrap'}}>
            <button onClick={isAnimating?stopRotation:startRotation} style={{
              background:isAnimating?'linear-gradient(135deg,#f44336,#d32f2f)':'linear-gradient(135deg,#667eea,#764ba2)',
              color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'
            }}>{isAnimating?'⏹ Stop':'🔄 Rotate'}</button>
            <button onClick={resetCamera} style={{background:'linear-gradient(135deg,#26a69a,#00796b)',color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'}}>🎯 Reset</button>
            {results?.boundary_surface && <button onClick={()=>setShowSurface(s=>!s)} style={{
              background:showSurface?'linear-gradient(135deg,#9C27B0,#6A1B9A)':'linear-gradient(135deg,#bbb,#888)',
              color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'
            }}>{showSurface?'👁 Hide Boundary':'👁 Show Boundary'}</button>}
          </div>

          <div ref={plotRef} style={{width:'100%',height:'400px',borderRadius:'8px',border:'1px solid #e0e0e0',background:'#fafafa'}} />

          {!results && <div style={{textAlign:'center',padding:'20px',color:'#999',fontSize:'0.88em'}}>
            🎨 Draw at least 3 red + 3 green dots, then click Train to see the 3D result here
          </div>}
        </div>
      </div>
    </div>
  );
}

export default DrawCanvas;