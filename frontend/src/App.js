import React, { useState, useEffect } from 'react';
import './App.css';
import DataGenerator from './components/DataGenerator';
import ModelControls from './components/ModelControls';
import Visualization from './components/Visualization';
import Explanation from './components/Explanation';
import GuidedScenarios from './components/GuidedScenarios';
// NEW v2.0 imports — three new tab components
import DrawCanvas  from './components/DrawCanvas';
import StoryMode   from './components/StoryMode';
import BattleMode  from './components/BattleMode';

function App() {
  const [data, setData] = useState(null);
  const [modelResults, setModelResults] = useState(null);
  const [currentAlgorithm, setCurrentAlgorithm] = useState('decision-tree');
  const [activeTab, setActiveTab] = useState('playground');
  const [isLoading, setIsLoading] = useState(false);
  const [dataType, setDataType] = useState('classification');

  // Update data type when new data is generated
  useEffect(() => {
    if (data && data.type) {
      setDataType(data.type);

      // FIX 1: Clear old model results when new data is generated
      setModelResults(null);

      const regressionAlgos = ['linear-regression'];
      const classificationAlgos = ['decision-tree', 'logistic-regression', 'knn'];

      // FIX 2: Only auto-switch algorithm if current one is INCOMPATIBLE with new data type
      // Previously it force-switched every time even if user had manually selected one
      if (data.type === 'regression' && !regressionAlgos.includes(currentAlgorithm)) {
        setCurrentAlgorithm('linear-regression');
      } else if (data.type === 'classification' && !classificationAlgos.includes(currentAlgorithm)) {
        setCurrentAlgorithm('decision-tree');
      }
    }
  }, [data]); // eslint-disable-line react-hooks/exhaustive-deps

  // Get available algorithms based on data type
  const getAvailableAlgorithms = () => {
    if (dataType === 'regression') {
      return [
        { value: 'linear-regression', label: '📈 Linear Regression', disabled: false },
        { value: 'decision-tree', label: '🌳 Decision Tree', disabled: true, note: '⚠️ Only for classification' },
        { value: 'logistic-regression', label: '🎯 Logistic Regression', disabled: true, note: '⚠️ Only for classification' },
        { value: 'knn', label: '👥 K-Nearest Neighbors', disabled: true, note: '⚠️ Only for classification' }
      ];
    } else {
      return [
        { value: 'decision-tree', label: '🌳 Decision Tree', disabled: false },
        { value: 'logistic-regression', label: '🎯 Logistic Regression', disabled: false },
        { value: 'knn', label: '👥 K-Nearest Neighbors', disabled: false },
        // FIX: Was disabled:true — changed to disabled:false so Linear Regression
        // can be selected even on classification data (useful for comparison/learning).
        // Warning message below the dropdown still informs user it's meant for regression.
        { value: 'linear-regression', label: '📈 Linear Regression', disabled: false, note: '⚠️ Best for regression' }
      ];
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🤖 ML Learning Sandbox</h1>
        <p>Interactive Machine Learning Simulator - Bina Code Likhe ML Sikho!</p>
        {data && activeTab === 'playground' && (
          <div style={{ 
            background: '#e3f2fd', 
            padding: '8px 15px', 
            borderRadius: '20px',
            display: 'inline-block',
            marginTop: '10px',
            fontSize: '0.9em'
          }}>
            📊 Current Data: <strong>{data.type === 'classification' ? '🎯 Classification' : '📈 Regression'}</strong> | 
            Samples: <strong>{data.n_samples || 'N/A'}</strong> | 
            {/* FIX 3: Show noise as percentage instead of raw decimal */}
            Noise: <strong>{data.noise !== undefined ? `${(data.noise * 100).toFixed(0)}%` : 'N/A'}</strong>
          </div>
        )}
      </header>

      {/* ── Tab navigation — original 2 tabs + 3 new v2.0 tabs ── */}
      <div className="tab-navigation">
        {/* ORIGINAL TAB 1 */}
        <button
          className={activeTab === 'playground' ? 'active' : ''}
          onClick={() => setActiveTab('playground')}
        >
          🎮 ML Playground
        </button>

        {/* NEW v2.0 TAB — Draw & Train */}
        <button
          className={activeTab === 'draw' ? 'active' : ''}
          onClick={() => setActiveTab('draw')}
        >
          ✏️ Draw & Train
        </button>

        {/* NEW v2.0 TAB — Story Mode */}
        <button
          className={activeTab === 'story' ? 'active' : ''}
          onClick={() => setActiveTab('story')}
        >
          📖 Story Mode
        </button>

        {/* NEW v2.0 TAB — Battle Mode */}
        <button
          className={activeTab === 'battle' ? 'active' : ''}
          onClick={() => setActiveTab('battle')}
        >
          ⚔️ Battle Mode
        </button>

        {/* ORIGINAL TAB 2 */}
        <button
          className={activeTab === 'scenarios' ? 'active' : ''}
          onClick={() => setActiveTab('scenarios')}
        >
          📚 Guided Scenarios
        </button>
      </div>

      {/* ── ORIGINAL TAB 1 content — 100% unchanged ── */}
      {activeTab === 'playground' && (
        <div className="container">
          <div className="sidebar">
            <DataGenerator 
              onDataGenerated={setData} 
              setIsLoading={setIsLoading} 
            />
            
            <div className="card">
              <h3>⚙️ Algorithm Settings</h3>
              <div className="form-group">
                <label>Select Algorithm:</label>
                <select 
                  value={currentAlgorithm} 
                  onChange={(e) => setCurrentAlgorithm(e.target.value)}
                  style={{ padding: '8px', width: '100%' }}
                >
                  {getAvailableAlgorithms().map(algo => (
                    <option 
                      key={algo.value} 
                      value={algo.value}
                      disabled={algo.disabled}
                      style={algo.disabled ? { color: '#999', fontStyle: 'italic' } : {}}
                    >
                      {algo.label} {algo.note || ''}
                    </option>
                  ))}
                </select>
                {dataType === 'regression' && currentAlgorithm !== 'linear-regression' && (
                  <small style={{ color: '#f44336', display: 'block', marginTop: '5px' }}>
                    ⚠️ Regression data ke liye Linear Regression use karo!
                  </small>
                )}
                {dataType === 'classification' && currentAlgorithm === 'linear-regression' && (
                  <small style={{ color: '#f44336', display: 'block', marginTop: '5px' }}>
                    ⚠️ Classification data ke liye Decision Tree/Logistic Regression use karo!
                  </small>
                )}
              </div>
            </div>

            <ModelControls 
              data={data} 
              algorithm={currentAlgorithm}
              onModelRun={setModelResults}
              setIsLoading={setIsLoading}
              dataType={dataType}
            />
          </div>
          
          <div className="main-content">
            <Visualization 
              data={data} 
              results={modelResults}
              algorithm={currentAlgorithm}
              isLoading={isLoading}
              dataType={dataType}
            />
            <Explanation 
              algorithm={currentAlgorithm} 
              dataType={dataType} 
            />
          </div>
        </div>
      )}

      {/* ── NEW v2.0 TAB content ── */}
      {activeTab === 'draw'    && <DrawCanvas />}
      {activeTab === 'story'   && <StoryMode />}
      {activeTab === 'battle'  && <BattleMode />}

      {/* ── ORIGINAL TAB 2 content — 100% unchanged ── */}
      {activeTab === 'scenarios' && (
        <div className="scenarios-container">
          <GuidedScenarios 
            onScenarioSelect={(scenario) => {
              setActiveTab('playground');
              if (scenario.algorithm) {
                setCurrentAlgorithm(scenario.algorithm);
              }
            }} 
          />
        </div>
      )}

      <footer className="App-footer">
        <p>Made with ❤️ for Hackathon | ML Learning Sandbox v2.0</p>
      </footer>
    </div>
  );
}

export default App;