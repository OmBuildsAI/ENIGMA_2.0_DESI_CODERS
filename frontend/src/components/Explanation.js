import React from 'react';

function Explanation({ algorithm, dataType }) {
  const explanations = {
    'linear-regression': {
      title: '📈 Linear Regression',
      description: 'Linear regression ek simple algorithm hai jo independent variables (X) aur dependent variable (y) ke beech linear relationship find karta hai.',
      suitableFor: 'regression',
      howItWorks: [
        '📌 Initialize weights and bias (usually with zeros)',
        '📌 Calculate predictions: y_pred = X * w + b',
        '📌 Calculate loss (MSE): (y - y_pred)²',
        '📌 Update weights using gradient descent',
        '📌 Repeat until convergence'
      ],
      whenToUse: 'Jab target variable continuous ho (price, temperature, etc.)',
      example: 'House price prediction based on size, location',
      prosCons: {
        pros: ['Simple to understand', 'Fast training', 'Works well for linear relationships'],
        cons: ['Assumes linear relationship', 'Sensitive to outliers']
      }
    },
    'logistic-regression': {
      title: '🎯 Logistic Regression',
      description: 'Logistic regression classification problems ke liye use hota hai. Ye probability output deta hai (0 ya 1).',
      suitableFor: 'classification',
      howItWorks: [
        '📌 Linear combination calculate karo: z = X * w + b',
        '📌 Sigmoid function apply karo: p = 1/(1 + e^-z)',
        '📌 Probability > 0.5 then class 1, else class 0',
        '📌 Cross-entropy loss minimize karo'
      ],
      whenToUse: 'Binary classification problems (yes/no, spam/not spam)',
      example: 'Email spam detection, disease diagnosis',
      prosCons: {
        pros: ['Probability output milta hai', 'Fast and efficient'],
        cons: ['Only linear decision boundary', 'Requires feature scaling']
      }
    },
    'knn': {
      title: '👥 K-Nearest Neighbors',
      description: 'KNN ek lazy learning algorithm hai jo naye point ke nearest k neighbors ko dekhkar prediction karta hai.',
      suitableFor: 'classification',
      howItWorks: [
        '📌 Choose number of neighbors (k)',
        '📌 Calculate distance from new point to all training points',
        '📌 Find k nearest neighbors',
        '📌 For classification: majority vote'
      ],
      whenToUse: 'Small datasets, decision boundaries complex ho',
      example: 'Recommendation systems, pattern recognition',
      prosCons: {
        pros: ['Simple to implement', 'No training phase'],
        cons: ['Slow for large datasets', 'Memory intensive']
      }
    },
    'decision-tree': {
      title: '🌳 Decision Tree',
      description: 'Decision tree ek tree-like structure hai jahan har node ek feature test karta hai aur har branch outcome represent karti hai.',
      suitableFor: 'classification',
      howItWorks: [
        '📌 Root node se start karo with all data',
        '📌 Best feature find karo for splitting',
        '📌 Data ko split karo based on feature',
        '📌 Recursively repeat for each child node'
      ],
      whenToUse: 'Jab interpretability important ho, non-linear relationships ho',
      example: 'Credit risk assessment, customer segmentation',
      prosCons: {
        pros: ['Easy to understand', 'Handles both numerical and categorical data'],
        cons: ['Prone to overfitting', 'Unstable']
      }
    }
  };

  const exp = explanations[algorithm] || explanations['linear-regression'];
  
  // Check if current algorithm is suitable for current data type
  const isSuitable = exp.suitableFor === dataType;
  
  return (
    <div className="card" style={{
      background: isSuitable ? 'linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%)' : '#fff3e0',
      borderLeft: isSuitable ? '4px solid #4CAF50' : '4px solid #f44336'
    }}>
      <h3>{exp.title}</h3>
      
      {!isSuitable && dataType && (
        <div style={{
          background: '#ffebee',
          padding: '10px',
          borderRadius: '5px',
          marginBottom: '15px',
          color: '#c62828',
          border: '1px solid #ffcdd2'
        }}>
          ⚠️ <strong>Warning:</strong> {exp.title} {exp.suitableFor === 'regression' ? 'regression' : 'classification'} ke liye hai, 
          lekin aapne <strong>{dataType === 'regression' ? '📈 Regression' : '🎯 Classification'}</strong> data select kiya hai!
        </div>
      )}
      
      <p>{exp.description}</p>
      
      <h4>🔍 How it works:</h4>
      <ul>
        {exp.howItWorks.map((step, i) => (
          <li key={i}>{step}</li>
        ))}
      </ul>
      
      <h4>💡 When to use:</h4>
      <p>{exp.whenToUse}</p>
      
      <h4>📋 Example:</h4>
      <p>{exp.example}</p>
      
      <div style={{ display: 'flex', gap: '20px', marginTop: '15px' }}>
        <div style={{ flex: 1 }}>
          <h4>✅ Pros:</h4>
          <ul>
            {exp.prosCons.pros.map((pro, i) => (
              <li key={i}>{pro}</li>
            ))}
          </ul>
        </div>
        <div style={{ flex: 1 }}>
          <h4>❌ Cons:</h4>
          <ul>
            {exp.prosCons.cons.map((con, i) => (
              <li key={i}>{con}</li>
            ))}
          </ul>
        </div>
      </div>
      
      <div className="visual-note">
        <strong>👁️ Visual Note:</strong> 
        {dataType === 'regression' 
          ? ' Graph mein dots actual values hain. Train Model click karne par regression line (red) dikhegi.'
          : ' Graph mein different colors different classes show karte hain. Train Model click karne par decision boundary dikhegi.'}
      </div>
    </div>
  );
}

export default Explanation;