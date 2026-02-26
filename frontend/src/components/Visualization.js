import React, { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist';

// ============================================================
// CHANGED: Entire rendering engine switched from Chart.js 2D
//          to Plotly.js 3D scatter + surface plots.
//
// All original features preserved and upgraded:
//  ✅ Training Data display         → 3D scatter (Feature1, Feature2, Class)
//  ✅ Class 0 / Class 1 coloring    → Red / Green 3D markers
//  ✅ Correct vs wrong predictions  → Color split + orange ✕ markers
//  ✅ Accuracy / R² / depth badges  → Unchanged, same JSX
//  ✅ Linear regression line        → 3D line trace
//
// New 3D features added:
//  🆕 Decision boundary SURFACE    → Semi-transparent Plotly surface
//  🆕 Auto-rotate animation        → requestAnimationFrame camera orbit
//  🆕 Show/Hide boundary toggle    → Button re-renders without surface
//  🆕 Reset View button            → Snaps camera back to default
//  🆕 Drag/zoom/pan                → Built-in Plotly interaction
//
// NEW v2.0 — Loss Curve Chart added:
//  🆕 LossCurveChart component     → SVG line graph below 3D plot
//  🆕 Shows training loss vs epoch → Visualises gradient descent
//  🆕 Dual-line (loss + accuracy)  → Classification only
//  🆕 Algorithm-aware x-axis label → "Iterations" / "Tree Depth" / "K Complexity"
// ============================================================

// ─────────────────────────────────────────────────────────────────────────────
// NEW v2.0 — LossCurveChart
// Pure SVG component — no extra npm packages required.
// Renders a loss (and optionally accuracy) curve from history[] array.
// Placed BELOW the 3D plot in the same card. Hidden when no history data.
// ─────────────────────────────────────────────────────────────────────────────
function LossCurveChart({ history, algorithm }) {
  if (!history || history.length < 2) return null;

  const W = 520, H = 180;
  const PAD = { top: 28, right: 60, bottom: 42, left: 58 };
  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top  - PAD.bottom;

  const losses     = history.map(h => h.loss);
  const accuracies = history.map(h => h.accuracy).filter(a => a !== null && a !== undefined);
  const epochs     = history.map(h => h.epoch);

  const minLoss = Math.min(...losses);
  const maxLoss = Math.max(...losses);
  const lossRange = maxLoss - minLoss || 1;

  // Map value → SVG coordinate
  const xPos = (i) => PAD.left + (i / (history.length - 1)) * innerW;
  const yLoss = (v) => PAD.top + innerH - ((v - minLoss) / lossRange) * innerH;
  const yAcc  = (v) => PAD.top + innerH - (v / 100) * innerH;

  // Build SVG polyline points strings
  const lossPoints = history.map((h, i) => `${xPos(i)},${yLoss(h.loss)}`).join(' ');
  const accPoints  = accuracies.length === history.length
    ? history.map((h, i) => `${xPos(i)},${yAcc(h.accuracy)}`).join(' ')
    : null;

  // X-axis label depends on algorithm
  const xAxisLabels = {
    'logistic-regression': 'Iterations →',
    'decision-tree':       'Tree Depth →',
    'knn':                 'Complexity (lower K = more fit) →',
    'linear-regression':   'Epochs →',
  };
  const xLabel = xAxisLabels[algorithm] || 'Steps →';

  // Y-axis tick values for loss
  const yTicks = [minLoss, minLoss + lossRange * 0.5, maxLoss];

  return (
    <div style={{
      marginTop: '14px',
      background: '#fafafa',
      borderRadius: '8px',
      border: '1px solid #e0e0e0',
      padding: '10px 12px 6px',
    }}>
      {/* Header row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px', marginBottom: '6px' }}>
        <span style={{ fontWeight: 'bold', fontSize: '0.88em', color: '#333' }}>
          📉 Training Loss Curve
        </span>
        <span style={{
          background: '#fff3e0', borderRadius: '12px', padding: '2px 10px',
          fontSize: '0.78em', color: '#e65100', border: '1px solid #ffcc80'
        }}>
          {algorithm === 'decision-tree' ? 'Loss = 1 − Accuracy (by depth)' :
           algorithm === 'knn'           ? 'Loss = Error rate (by complexity)' :
           algorithm === 'linear-regression' ? 'Loss = Mean Squared Error' :
                                              'Loss = Cross-Entropy'}
        </span>
        {accPoints && (
          <span style={{
            background: '#e8f5e9', borderRadius: '12px', padding: '2px 10px',
            fontSize: '0.78em', color: '#2e7d32', border: '1px solid #c8e6c9'
          }}>
            — Loss &nbsp;— Accuracy %
          </span>
        )}
      </div>

      {/* SVG Chart */}
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', overflow: 'visible' }}>

        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac, i) => (
          <line key={i}
            x1={PAD.left} x2={PAD.left + innerW}
            y1={PAD.top + frac * innerH} y2={PAD.top + frac * innerH}
            stroke="#e8e8e8" strokeWidth="1"
          />
        ))}

        {/* Axes */}
        <line x1={PAD.left} x2={PAD.left + innerW} y1={PAD.top + innerH} y2={PAD.top + innerH}
          stroke="#bbb" strokeWidth="1.5" />
        <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + innerH}
          stroke="#bbb" strokeWidth="1.5" />

        {/* Accuracy line (dashed green) — only for classification */}
        {accPoints && (
          <polyline
            points={accPoints}
            fill="none"
            stroke="#4CAF50"
            strokeWidth="1.8"
            strokeDasharray="5,3"
            opacity="0.85"
          />
        )}

        {/* Loss line (solid blue) */}
        <polyline
          points={lossPoints}
          fill="none"
          stroke="#1565C0"
          strokeWidth="2.2"
          opacity="0.9"
        />

        {/* Loss area fill (subtle) */}
        <polyline
          points={`${PAD.left},${PAD.top + innerH} ${lossPoints} ${PAD.left + innerW},${PAD.top + innerH}`}
          fill="rgba(21,101,192,0.07)"
          stroke="none"
        />

        {/* Data point dots on loss line */}
        {history.map((h, i) => (
          <circle key={i}
            cx={xPos(i)} cy={yLoss(h.loss)}
            r="3" fill="#1565C0" stroke="#fff" strokeWidth="1"
            opacity="0.9"
          />
        ))}

        {/* Y-axis ticks + labels (loss) */}
        {yTicks.map((v, i) => (
          <g key={i}>
            <line x1={PAD.left - 4} x2={PAD.left} y1={yLoss(v)} y2={yLoss(v)}
              stroke="#999" strokeWidth="1" />
            <text x={PAD.left - 7} y={yLoss(v) + 4}
              textAnchor="end" fontSize="9" fill="#777"
            >{v.toFixed(v < 0.1 ? 3 : 2)}</text>
          </g>
        ))}

        {/* Y-axis label */}
        <text
          x={14} y={PAD.top + innerH / 2}
          textAnchor="middle" fontSize="9.5" fill="#555"
          transform={`rotate(-90, 14, ${PAD.top + innerH / 2})`}
        >Loss</text>

        {/* X-axis ticks + labels (epoch index) */}
        {[0, Math.floor(history.length / 2), history.length - 1].map((idx) => (
          <g key={idx}>
            <line
              x1={xPos(idx)} x2={xPos(idx)}
              y1={PAD.top + innerH} y2={PAD.top + innerH + 4}
              stroke="#999" strokeWidth="1"
            />
            <text
              x={xPos(idx)} y={PAD.top + innerH + 14}
              textAnchor="middle" fontSize="9" fill="#777"
            >{epochs[idx]}</text>
          </g>
        ))}

        {/* X-axis label */}
        <text
          x={PAD.left + innerW / 2} y={H - 4}
          textAnchor="middle" fontSize="9.5" fill="#555"
        >{xLabel}</text>

        {/* Accuracy right-side Y axis label */}
        {accPoints && (
          <text
            x={W - 12} y={PAD.top + innerH / 2}
            textAnchor="middle" fontSize="9" fill="#4CAF50"
            transform={`rotate(90, ${W - 12}, ${PAD.top + innerH / 2})`}
          >Acc %</text>
        )}

        {/* Final loss value callout */}
        <text
          x={xPos(history.length - 1) + 6}
          y={yLoss(losses[losses.length - 1]) - 5}
          fontSize="9" fill="#1565C0" fontWeight="bold"
        >{losses[losses.length - 1].toFixed(3)}</text>

      </svg>

      {/* Educational caption below chart */}
      <div style={{ fontSize: '0.76em', color: '#888', marginTop: '2px', textAlign: 'center' }}>
        {algorithm === 'logistic-regression' &&
          '💡 Loss decreases as the model iterates — this IS gradient descent happening visually.'}
        {algorithm === 'decision-tree' &&
          '💡 Loss drops as tree depth increases. Too deep = overfitting (memorising the training data).'}
        {algorithm === 'knn' &&
          '💡 Lower K = more complex boundary = lower training loss, but can overfit. Higher K = smoother.'}
        {algorithm === 'linear-regression' &&
          '💡 Loss = Mean Squared Error. Watch it decrease as the line finds the best fit.'}
      </div>
    </div>
  );
}


// ─────────────────────────────────────────────────────────────────────────────
// MAIN Visualization component — 100% original code preserved below
// Only addition: <LossCurveChart /> inserted after the 3D plot div
// ─────────────────────────────────────────────────────────────────────────────

function Visualization({ data, results, algorithm, isLoading, dataType }) {
  const plotRef  = useRef(null);
  const animRef  = useRef(null);   // holds requestAnimationFrame id
  const [isAnimating, setIsAnimating]   = useState(false);
  const [showSurface, setShowSurface]   = useState(true);

  // ── Helper: algorithm display label ──────────────────────
  const getAlgoLabel = (algo) => ({
    'decision-tree':        '🌳 Decision Tree',
    'logistic-regression':  '🎯 Logistic Regression',
    'knn':                  '👥 KNN',
    'linear-regression':    '📈 Linear Regression',
  }[algo] || algo);

  // ── Main render effect ────────────────────────────────────
  useEffect(() => {
    if (!data || !data.X) return;
    dataType === 'classification' ? render3DClassification() : render3DRegression();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, results, algorithm, isLoading, dataType, showSurface]);

  // Cleanup animation on unmount
  useEffect(() => {
    return () => { if (animRef.current) cancelAnimationFrame(animRef.current); };
  }, []);

  // ── 3D Classification ─────────────────────────────────────
  const render3DClassification = () => {
    const r = results?.results;
    const traces = [];

    // Separate points: class0-correct, class1-correct, wrong
    const c0x=[], c0y=[], c0z=[];
    const c1x=[], c1y=[], c1z=[];
    const wx=[],  wy=[],  wz=[];

    data.X.forEach((pt, i) => {
      const actual    = Math.round(data.y[i]);
      const predicted = r?.predictions?.[i];
      const isWrong   = predicted !== undefined && predicted !== actual;

      if (isWrong) {
        wx.push(pt[0]); wy.push(pt[1]); wz.push(data.y[i]);
      } else if (actual === 0) {
        c0x.push(pt[0]); c0y.push(pt[1]); c0z.push(data.y[i]);
      } else {
        c1x.push(pt[0]); c1y.push(pt[1]); c1z.push(data.y[i]);
      }
    });

    // Trace: Class 0 — Red dots
    traces.push({
      type: 'scatter3d', mode: 'markers',
      name: r ? 'Class 0 ✅ Correct' : 'Class 0',
      x: c0x, y: c0y, z: c0z,
      marker: { size: 6, color: '#F44336', opacity: 0.85, line: { color: '#B71C1C', width: 1 } },
      hovertemplate: 'F1: %{x:.2f}<br>F2: %{y:.2f}<br>Class: 0<extra></extra>',
    });

    // Trace: Class 1 — Green dots
    traces.push({
      type: 'scatter3d', mode: 'markers',
      name: r ? 'Class 1 ✅ Correct' : 'Class 1',
      x: c1x, y: c1y, z: c1z,
      marker: { size: 6, color: '#4CAF50', opacity: 0.85, line: { color: '#1B5E20', width: 1 } },
      hovertemplate: 'F1: %{x:.2f}<br>F2: %{y:.2f}<br>Class: 1<extra></extra>',
    });

    // Trace: Wrong predictions — Orange ✕ markers
    if (wx.length > 0) {
      traces.push({
        type: 'scatter3d', mode: 'markers',
        name: `❌ Wrong Predictions (${wx.length})`,
        x: wx, y: wy, z: wz,
        marker: { size: 10, color: '#FF9800', symbol: 'cross', opacity: 1, line: { color: '#E65100', width: 2 } },
        hovertemplate: 'F1: %{x:.2f}<br>F2: %{y:.2f}<br>⚠️ Mispredicted<extra></extra>',
      });
    }

    // Trace: Decision Boundary Surface (semi-transparent)
    // Uses boundary_surface from backend: 2D grid of P(class=1) values
    // Colorscale: red=Class0 zone, white=boundary at P=0.5, green=Class1 zone
    if (r?.boundary_surface && showSurface) {
      const s = r.boundary_surface;
      traces.push({
        type: 'surface',
        name: 'Decision Boundary',
        x: s.x1, y: s.x2, z: s.z,
        colorscale: [
          [0,    'rgba(244,67,54,0.4)'],
          [0.45, 'rgba(244,67,54,0.15)'],
          [0.5,  'rgba(255,255,255,0.75)'],
          [0.55, 'rgba(76,175,80,0.15)'],
          [1,    'rgba(76,175,80,0.4)'],
        ],
        // FIX 2: Was 0.75 — reduced to 0.55 so data points are not swallowed inside surface
        opacity: 0.55,
        showscale: true,
        colorbar: {
          title: { text: 'P(Class=1)', side: 'right' },
          thickness: 14, len: 0.5, x: 1.02,
        },
        contours: {
          z: { show: true, usecolormap: true, highlightcolor: '#9C27B0', project: { z: false } }
        },
        hovertemplate: 'F1: %{x:.2f}<br>F2: %{y:.2f}<br>P(1): %{z:.2f}<extra>Boundary</extra>',
      });
    }

    // FIX 4: Was `📊 ${getAlgoLabel(...)}` — removed leading 📊 emoji that duplicated algo emoji
    const titleText = isLoading
      ? '⏳ Training in progress...'
      : r?.accuracy
        ? `✅ Trained! Accuracy: ${(r.accuracy * 100).toFixed(1)}%  ·  ${getAlgoLabel(algorithm)}`
        : `${getAlgoLabel(algorithm)}  ·  Awaiting Training`;

    const layout = build3DLayout(titleText, r ? '#2e7d32' : '#333', {
      // FIX 1: Was title: 'Feature 1' (plain string) — Plotly 3D ignores plain strings,
      //         must be { text, font } object to actually render the axis label
      xaxis: { title: { text: 'Feature 1',      font: { size: 11 } } },
      yaxis: { title: { text: 'Feature 2',      font: { size: 11 } } },
      zaxis: { title: { text: 'Class (0 or 1)', font: { size: 11 } },
               tickvals: [0, 1], ticktext: ['0', '1'], range: [-0.3, 1.3] },
    });

    Plotly.react(plotRef.current, traces, layout, plotlyConfig());
  };

  // ── 3D Regression ─────────────────────────────────────────
  const render3DRegression = () => {
    const r = results?.results;
    const traces = [];

    // Scatter: actual data points coloured by target value
    traces.push({
      type: 'scatter3d', mode: 'markers',
      name: 'Data Points',
      x: data.X.map(p => p[0]),
      y: data.X.map(p => p[0]),  // 1-feature: repeat x on y-axis
      z: data.y,
      marker: {
        size: 5, color: data.y, colorscale: 'Viridis', opacity: 0.8,
        showscale: true,
        colorbar: { title: { text: 'Target', side: 'right' }, thickness: 14, len: 0.5 },
      },
      hovertemplate: 'X: %{x:.2f}<br>Y (target): %{z:.2f}<extra></extra>',
    });

    // Line: fitted regression line
    if (r?.line_data) {
      traces.push({
        type: 'scatter3d', mode: 'lines',
        name: `Regression Line  (R²=${r.r2_score?.toFixed(3) ?? 'N/A'})`,
        x: r.line_data.x,
        y: r.line_data.x,
        z: r.line_data.y,
        line: { color: '#FF6B35', width: 7 },
        hovertemplate: 'X: %{x:.2f}<br>Pred: %{z:.2f}<extra>Fit</extra>',
      });
    }

    // FIX 4: Was `📊 Regression Data` — removed leading 📊 for consistency
    const titleText = r?.r2_score !== undefined
      ? `✅ Trained! R² Score: ${r.r2_score.toFixed(3)}  ·  Linear Regression`
      : 'Regression Data  ·  Awaiting Training';

    const layout = build3DLayout(titleText, r ? '#1565C0' : '#333', {
      // FIX 1: Plain string titles → {text, font} objects for regression axes too
      xaxis: { title: { text: 'Feature X', font: { size: 11 } } },
      yaxis: { title: { text: 'Feature X', font: { size: 11 } } },
      zaxis: { title: { text: 'Target Y',  font: { size: 11 } } },
    });

    Plotly.react(plotRef.current, traces, layout, plotlyConfig());
  };

  // ── Shared layout builder ─────────────────────────────────
  const build3DLayout = (titleText, titleColor, axes) => ({
    title: {
      text: titleText,
      font: { size: 13, color: titleColor, family: 'monospace' },
    },
    scene: {
      xaxis: { ...axes.xaxis, backgroundcolor: '#f8f9fa', gridcolor: '#ddd', showbackground: true },
      yaxis: { ...axes.yaxis, backgroundcolor: '#f8f9fa', gridcolor: '#ddd', showbackground: true },
      zaxis: { ...axes.zaxis, backgroundcolor: '#f0f0f0', gridcolor: '#ccc', showbackground: true },
      camera: { eye: { x: 1.6, y: 1.6, z: 1.1 }, center: { x: 0, y: 0, z: -0.05 } },
      // FIX 3: Was { x: 1.2, y: 1.2, z: 0.75 } — plot was too small and shifted off-center
      //         Changed to { x: 1, y: 1, z: 0.6 } for better fill and centering
      aspectratio: { x: 1, y: 1, z: 0.6 },
    },
    legend: { x: 0, y: 1, bgcolor: 'rgba(255,255,255,0.85)', bordercolor: '#ccc', borderwidth: 1 },
    margin: { l: 0, r: 0, t: 45, b: 0 },
    paper_bgcolor: '#fafafa',
  });

  const plotlyConfig = () => ({
    responsive: true,
    displayModeBar: true,
    modeBarButtonsToRemove: ['toImage'],
    displaylogo: false,
  });

  // ── Auto-rotate animation ─────────────────────────────────
  const startRotation = () => {
    if (!plotRef.current || isAnimating) return;
    setIsAnimating(true);
    let angle = 0;
    const rotate = () => {
      angle += 0.7;
      const rad = (angle * Math.PI) / 180;
      Plotly.relayout(plotRef.current, {
        'scene.camera.eye': { x: 1.8 * Math.cos(rad), y: 1.8 * Math.sin(rad), z: 1.1 }
      });
      animRef.current = requestAnimationFrame(rotate);
    };
    animRef.current = requestAnimationFrame(rotate);
  };

  const stopRotation = () => {
    if (animRef.current) cancelAnimationFrame(animRef.current);
    animRef.current = null;
    setIsAnimating(false);
  };

  const resetCamera = () => {
    if (!plotRef.current) return;
    stopRotation();
    Plotly.relayout(plotRef.current, {
      'scene.camera': { eye: { x: 1.6, y: 1.6, z: 1.1 }, center: { x: 0, y: 0, z: -0.05 } }
    });
  };

  const r = results?.results;

  return (
    <div className="card" style={{ minHeight: '580px' }}>
      <h3>📈 Visualization</h3>

      {/* ===== METRICS DISPLAY AFTER TRAINING — unchanged from original ===== */}
      {r && (
        <div style={{ display: 'flex', gap: '12px', marginBottom: '10px', flexWrap: 'wrap' }}>

          {r.accuracy !== undefined && r.accuracy > 0 && (
            <div style={{ background: '#e8f5e9', padding: '6px 14px', borderRadius: '20px', border: '1px solid #4CAF50', fontSize: '0.9em' }}>
              🎯 Accuracy: <strong>{(r.accuracy * 100).toFixed(1)}%</strong>
            </div>
          )}

          {r.r2_score !== undefined && r.r2_score !== 0 && (
            <div style={{ background: '#e3f2fd', padding: '6px 14px', borderRadius: '20px', border: '1px solid #2196F3', fontSize: '0.9em' }}>
              📈 R² Score: <strong>{r.r2_score.toFixed(3)}</strong>
            </div>
          )}

          {r.tree_depth !== undefined && (
            <div style={{ background: '#f3e5f5', padding: '6px 14px', borderRadius: '20px', border: '1px solid #9C27B0', fontSize: '0.9em' }}>
              🌳 Tree Depth: <strong>{r.tree_depth}</strong>
            </div>
          )}

          {r.n_neighbors_used !== undefined && (
            <div style={{ background: '#fff3e0', padding: '6px 14px', borderRadius: '20px', border: '1px solid #FF9800', fontSize: '0.9em' }}>
              👥 K Neighbors: <strong>{r.n_neighbors_used}</strong>
            </div>
          )}

        </div>
      )}

      {/* ===== 3D CONTROLS — new buttons for rotation, reset, surface toggle ===== */}
      <div style={{ display: 'flex', gap: '8px', marginBottom: '10px', flexWrap: 'wrap', alignItems: 'center' }}>

        <button
          onClick={isAnimating ? stopRotation : startRotation}
          style={{
            background: isAnimating
              ? 'linear-gradient(135deg,#f44336,#d32f2f)'
              : 'linear-gradient(135deg,#667eea,#764ba2)',
            color: '#fff', border: 'none', borderRadius: '20px',
            padding: '6px 16px', cursor: 'pointer', fontSize: '0.85em', fontWeight: 'bold',
          }}
        >
          {isAnimating ? '⏹ Stop Rotation' : '🔄 Auto Rotate'}
        </button>

        <button
          onClick={resetCamera}
          style={{
            background: 'linear-gradient(135deg,#26a69a,#00796b)',
            color: '#fff', border: 'none', borderRadius: '20px',
            padding: '6px 16px', cursor: 'pointer', fontSize: '0.85em', fontWeight: 'bold',
          }}
        >
          🎯 Reset View
        </button>

        {r?.boundary_surface && (
          <button
            onClick={() => setShowSurface(s => !s)}
            style={{
              background: showSurface
                ? 'linear-gradient(135deg,#9C27B0,#6A1B9A)'
                : 'linear-gradient(135deg,#bbb,#888)',
              color: '#fff', border: 'none', borderRadius: '20px',
              padding: '6px 16px', cursor: 'pointer', fontSize: '0.85em', fontWeight: 'bold',
            }}
          >
            {showSurface ? '👁 Hide Boundary' : '👁 Show Boundary'}
          </button>
        )}

        <span style={{ fontSize: '0.78em', color: '#999' }}>
          🖱 Drag to rotate · Scroll to zoom · Double-click to reset
        </span>
      </div>

      {/* ===== 3D PLOT CONTAINER ===== */}
      <div
        ref={plotRef}
        style={{
          width: '100%', height: '440px',
          borderRadius: '8px', overflow: 'hidden',
          border: '1px solid #e0e0e0', background: '#fafafa',
        }}
      />

      {/* ===== HINT when data loaded but not yet trained ===== */}
      {!r && data && (
        <div style={{
          marginTop: '8px', padding: '8px 12px',
          background: '#e3f2fd', borderRadius: '8px',
          fontSize: '0.85em', color: '#1565C0', border: '1px solid #90CAF9',
        }}>
          💡 Train the model to see the <strong>3D decision boundary surface</strong> appear between the classes!
        </div>
      )}

      {/* ===== NEW v2.0 — LOSS CURVE CHART ===== */}
      {/* Appears only after training, only when backend returns history[] data */}
      {/* Uses pure SVG — no extra dependencies */}
      {r?.history && r.history.length >= 2 && (
        <LossCurveChart history={r.history} algorithm={algorithm} />
      )}

    </div>
  );
}

export default Visualization;