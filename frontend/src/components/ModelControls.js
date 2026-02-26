import React, { useState } from 'react';
import axios from 'axios';

function ModelControls({ data, algorithm, onModelRun, setIsLoading }) {
  const [learningRate, setLearningRate] = useState(0.01);
  const [epochs, setEpochs] = useState(100);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  const runModel = async () => {
    if (!data) {
      alert('❌ Pehle data generate karo!');
      return;
    }

    setTraining(true);
    setError('');
    setSuccessMsg('');
    if (setIsLoading) setIsLoading(true);
    
    try {
      console.log('📤 Sending training request:', {
        X: data.X,
        y: data.y,
        algorithm: algorithm,
        learning_rate: Number(learningRate),
        epochs: Number(epochs)
      });

      const response = await axios.post('http://localhost:5000/api/train-model', {
        X: data.X,
        y: data.y,
        algorithm: algorithm,
        learning_rate: Number(learningRate),
        epochs: Number(epochs)
      });
      
      console.log('📥 Training response:', response.data);
      
      if (response.data.success) {
        // ✅ FIX: Pass FULL response.data (not just response.data.results)
        // Visualization.js expects: results.results.accuracy
        // So we need the wrapper: { success: true, results: { accuracy, predictions, ... } }
        // Previously was: onModelRun(response.data.results) — this BROKE visualization
        onModelRun(response.data);

        // Show success in UI (not alert - less disruptive to visualization)
        const r = response.data.results;
        if (r.accuracy && r.accuracy > 0) {
          setSuccessMsg(`✅ Training done! Accuracy: ${(r.accuracy * 100).toFixed(1)}%`);
        } else if (r.r2_score !== undefined && r.r2_score !== 0) {
          setSuccessMsg(`✅ Training done! R² Score: ${r.r2_score.toFixed(3)}`);
        } else {
          setSuccessMsg('✅ Model training successful!');
        }

      } else {
        setError(response.data.error || 'Training failed');
      }

    } catch (err) {
      console.error('❌ Training error:', err);
      
      // Check if backend is running
      try {
        await axios.get('http://localhost:5000/api/health');
        setError('❌ Model training failed! Check backend logs.');
      } catch (healthError) {
        setError('❌ Backend server not reachable! Make sure backend is running on port 5000.');
      }
    }
    
    setTraining(false);
    if (setIsLoading) setIsLoading(false);
  };

  return (
    <div className="card">
      <h3>🎮 Model Controls</h3>
      
      <div className="form-group">
        <label>Learning Rate: {learningRate}</label>
        <input 
          type="range" 
          min="0.001" 
          max="1" 
          step="0.001"
          value={learningRate}
          onChange={(e) => setLearningRate(parseFloat(e.target.value))}
        />
        <small style={{ display: 'block', color: '#666' }}>
          {learningRate < 0.01 ? '🐢 Very slow learning' : 
           learningRate < 0.1  ? '🚶 Normal learning' :
           learningRate < 0.5  ? '🏃 Fast learning' : '⚡ Very fast (may overshoot)'}
        </small>
      </div>
      
      <div className="form-group">
        <label>Epochs: {epochs}</label>
        <input 
          type="range" 
          min="10" 
          max="1000" 
          value={epochs}
          onChange={(e) => setEpochs(parseInt(e.target.value))}
        />
        <small style={{ display: 'block', color: '#666' }}>
          {epochs < 50  ? '⚠️ Too few - may underfit' :
           epochs < 200 ? '✅ Good range' :
           epochs < 500 ? '🔄 Many iterations' : '⚠️ Too many - may overfit'}
        </small>
      </div>
      
      <button 
        onClick={runModel} 
        disabled={training || !data}
        style={{
          background: training ? '#ccc' : 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
          padding: '12px',
          fontSize: '16px',
          fontWeight: 'bold',
          width: '100%',
          cursor: training ? 'not-allowed' : 'pointer'
        }}
      >
        {training ? '⏳ Training Model...' : '🎯 Train Model'}
      </button>

      {/* Error message */}
      {error && (
        <div style={{ 
          marginTop: '15px', 
          color: '#d32f2f',
          background: '#ffebee',
          padding: '10px',
          borderRadius: '5px',
          fontSize: '0.9em',
          border: '1px solid #ffcdd2'
        }}>
          <strong>❌ Error:</strong> {error}
        </div>
      )}

      {/* Success message - replaces old alert() */}
      {successMsg && !error && (
        <div style={{ 
          marginTop: '15px', 
          color: '#2e7d32',
          background: '#e8f5e9',
          padding: '10px',
          borderRadius: '5px',
          fontSize: '0.9em',
          border: '1px solid #c8e6c9'
        }}>
          {successMsg}
        </div>
      )}

      {/* Ready to train status */}
      {data && !training && !successMsg && !error && (
        <div style={{ 
          marginTop: '15px', 
          padding: '10px', 
          background: '#e8f5e8', 
          borderRadius: '5px',
          fontSize: '0.9em',
          color: '#2e7d32'
        }}>
          <strong>✅ Ready to train!</strong> Click "Train Model" to start.
        </div>
      )}
    </div>
  );
}

export default ModelControls;