import React, { useState } from 'react';
import axios from 'axios';

function DataGenerator({ onDataGenerated, setIsLoading }) {
  const [dataType, setDataType] = useState('classification');
  const [nSamples, setNSamples] = useState(100);
  const [noise, setNoise] = useState(0.0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  const generateData = async () => {
    setLoading(true);
    setError('');
    setSuccessMsg('');
    if (setIsLoading) setIsLoading(true);
    
    try {
      console.log('📤 Sending data generation request:', {
        data_type: dataType,
        n_samples: Number(nSamples),
        noise: Number(noise)
      });

      const response = await axios.post('http://localhost:5000/api/generate-data', {
        data_type: dataType,
        n_samples: Number(nSamples),
        noise: Number(noise)
      });
      
      console.log('📥 Received response:', response.data);
      
      if (response.data.success) {
        onDataGenerated(response.data);
        // FIX: Replaced alert() with inline message
        // alert() blocks UI and disrupts chart rendering
        setSuccessMsg(`✅ Generated! ${nSamples} samples, Noise: ${(noise * 100).toFixed(0)}%`);
      } else {
        setError('Error: ' + response.data.error);
      }
    } catch (err) {
      console.error('❌ Error generating data:', err);
      setError('❌ Backend se connect nahi ho pa raha! Check: backend run ho raha hai? (python app.py)');
    }
    
    setLoading(false);
    if (setIsLoading) setIsLoading(false);
  };

  const getDensityDescription = () => {
    if (nSamples < 30)  return '🔴 Very Sparse';
    if (nSamples < 100) return '🟡 Sparse';
    if (nSamples < 300) return '🟢 Medium';
    return '🔵 Dense';
  };

  const getNoiseDescription = () => {
    if (noise < 0.1) return '🔵 Clean';
    if (noise < 0.2) return '🟢 Low Noise';
    if (noise < 0.3) return '🟡 Medium Noise';
    if (noise < 0.4) return '🟠 High Noise';
    return '🔴 Very Noisy';
  };

  return (
    <div className="card">
      <h3>📊 Data Generator</h3>
      
      <div className="form-group">
        <label>Data Type:</label>
        <select 
          value={dataType} 
          onChange={(e) => { setDataType(e.target.value); setSuccessMsg(''); }}
          style={{ padding: '8px', width: '100%' }}
        >
          <option value="classification">🎯 Classification (Binary)</option>
          <option value="regression">📈 Regression (Continuous)</option>
        </select>
      </div>
      
      <div className="form-group">
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <label>Samples: <strong>{nSamples}</strong></label>
          <span style={{ fontSize: '0.9em' }}>{getDensityDescription()}</span>
        </div>
        <input 
          type="range" min="10" max="500" value={nSamples}
          onChange={(e) => setNSamples(parseInt(e.target.value))}
          style={{ width: '100%' }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8em' }}>
          <span>10</span><span>100</span><span>250</span><span>500</span>
        </div>
      </div>

      <div className="form-group">
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <label>Noise: <strong>{noise.toFixed(2)}</strong></label>
          <span style={{ fontSize: '0.9em' }}>{getNoiseDescription()}</span>
        </div>
        <input 
          type="range" min="0" max="0.5" step="0.01" value={noise}
          onChange={(e) => setNoise(parseFloat(e.target.value))}
          style={{ width: '100%' }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8em' }}>
          <span>Clean (0)</span><span>Noisy (0.5)</span>
        </div>
      </div>

      {error && (
        <div style={{ color: '#d32f2f', background: '#ffebee', padding: '10px', borderRadius: '5px', margin: '10px 0', fontSize: '0.9em' }}>
          ❌ {error}
        </div>
      )}

      {successMsg && !error && (
        <div style={{ color: '#2e7d32', background: '#e8f5e9', padding: '10px', borderRadius: '5px', margin: '10px 0', fontSize: '0.9em', border: '1px solid #c8e6c9' }}>
          {successMsg}
        </div>
      )}
      
      <button 
        onClick={generateData} disabled={loading}
        style={{
          background: loading ? '#ccc' : 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
          padding: '12px', fontSize: '16px', fontWeight: 'bold', width: '100%'
        }}
      >
        {loading ? '⏳ Generating...' : '🚀 Generate Data'}
      </button>

      <div style={{ marginTop: '15px', padding: '10px', background: '#f5f5f5', borderRadius: '5px', fontSize: '0.9em' }}>
        <strong>📋 Current Settings:</strong>
        <ul style={{ margin: '5px 0 0 20px' }}>
          <li>Type: {dataType === 'classification' ? '🎯 Classification' : '📈 Regression'}</li>
          <li>Samples: {nSamples} points ({getDensityDescription()})</li>
          <li>Noise: {(noise * 100).toFixed(0)}% ({getNoiseDescription()})</li>
        </ul>
      </div>
    </div>
  );
}

export default DataGenerator;