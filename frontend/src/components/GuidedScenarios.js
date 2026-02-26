import React from 'react';

function GuidedScenarios({ onScenarioSelect }) {
  const scenarios = [
    {
      id: 1,
      title: "🎯 Gradient Descent ka Magic",
      description: "Sikho ki kaise gradient descent automatically sahi parameters find karta hai.",
      concept: "Gradient Descent",
      difficulty: "Beginner",
      algorithm: "linear-regression",
    }
  ];

  return (
    <div className="card">
      <h3>📚 Guided Learning Scenarios</h3>
      {scenarios.map(scenario => (
        <div 
          key={scenario.id} 
          className="scenario-item"
          onClick={() => onScenarioSelect(scenario)}
        >
          <h4>{scenario.title}</h4>
          <p>{scenario.description}</p>
          <div className="scenario-meta">
            <span className="concept">{scenario.concept}</span>
            <span className="difficulty">{scenario.difficulty}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// ✅ DEFAULT EXPORT
export default GuidedScenarios;