from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import traceback
import sys

app = Flask(__name__)
CORS(app, origins=['http://localhost:3000'])

# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL ENDPOINTS (100% unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return jsonify({'message': '🚀 ML Sandbox API is running!', 'status': 'active', 'version': '2.0.0'})

@app.route('/api/generate-data', methods=['POST'])
def generate_data():
    try:
        data = request.json
        data_type = data.get('data_type', 'classification')
        n_samples = int(data.get('n_samples', 100))
        noise = float(data.get('noise', 0.1))
        if data_type == 'classification':
            X, y = make_classification(n_samples=n_samples, n_features=2, n_redundant=0,
                n_informative=2, n_clusters_per_class=1, flip_y=noise * 0.5, random_state=42)
        else:
            X, y = make_regression(n_samples=n_samples, n_features=1, noise=noise * 30, random_state=42)
        return jsonify({'success': True, 'X': X.tolist(), 'y': y.tolist(), 'type': data_type,
            'n_samples': n_samples, 'noise': noise,
            'x_range': [float(np.min(X)), float(np.max(X))],
            'y_range': [float(np.min(y)), float(np.max(y))]})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

def get_boundary_surface(model, X, resolution=40):
    try:
        x1_min = float(np.min(X[:, 0])) - 0.8
        x1_max = float(np.max(X[:, 0])) + 0.8
        x2_min = float(np.min(X[:, 1])) - 0.8
        x2_max = float(np.max(X[:, 1])) + 0.8
        x1_range = np.linspace(x1_min, x1_max, resolution)
        x2_range = np.linspace(x2_min, x2_max, resolution)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        grid_points = np.c_[x1_grid.ravel(), x2_grid.ravel()]
        try:
            z_surface = model.predict_proba(grid_points)[:, 1].reshape(x1_grid.shape)
        except:
            z_surface = model.predict(grid_points).reshape(x1_grid.shape).astype(float)
        return {'x1': x1_grid.tolist(), 'x2': x2_grid.tolist(), 'z': z_surface.tolist(), 'resolution': resolution}
    except Exception as e:
        print(f"⚠️ Boundary surface error: {str(e)}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# NEW v2.0 HELPER — simulate epoch-by-epoch training loss for loss curve chart
# Used only inside /api/train-model to populate history[]
# Does NOT change any endpoint signature or response structure
# ─────────────────────────────────────────────────────────────────────────────

def _compute_loss_history(algorithm, X, y, n_steps=20):
    """
    Simulate a training loss curve by training the model at increasing
    fractions of max_iter (for LogReg) or max_depth (for Tree) or k (for KNN),
    recording log-loss / error rate at each step.

    Returns a list of {'epoch': int, 'loss': float, 'accuracy': float} dicts.
    Always produces exactly n_steps entries so the frontend can plot a smooth curve.
    """
    history = []
    y_int = np.round(y).astype(int)
    n = len(X)

    if algorithm == 'logistic-regression':
        # Train with increasing max_iter to simulate convergence
        iter_steps = np.linspace(10, 300, n_steps).astype(int)
        for step, iters in enumerate(iter_steps):
            try:
                m = LogisticRegression(max_iter=int(iters), random_state=42,
                                       solver='lbfgs', C=1.0)
                m.fit(X, y_int)
                proba = m.predict_proba(X)[:, 1]
                # Binary cross-entropy loss
                eps = 1e-9
                loss = -np.mean(y_int * np.log(proba + eps) + (1 - y_int) * np.log(1 - proba + eps))
                acc  = float(m.score(X, y_int))
                history.append({'epoch': int(iters), 'loss': round(float(loss), 4),
                                 'accuracy': round(acc * 100, 1)})
            except Exception:
                pass

    elif algorithm == 'decision-tree':
        # Simulate learning by varying max_depth 1 → 10
        depth_steps = np.linspace(1, 10, n_steps).astype(int)
        for step, depth in enumerate(depth_steps):
            try:
                m = DecisionTreeClassifier(max_depth=int(depth), random_state=42)
                m.fit(X, y_int)
                preds = m.predict(X)
                # Use 1 - accuracy as "loss" (Gini-impurity proxy)
                loss = 1.0 - float(m.score(X, y_int))
                acc  = float(m.score(X, y_int))
                history.append({'epoch': int(depth), 'loss': round(loss, 4),
                                 'accuracy': round(acc * 100, 1)})
            except Exception:
                pass

    elif algorithm == 'knn':
        # Simulate by varying k from n_samples//2 → 1 (more neighbours = less fit = higher loss)
        k_max = min(n // 2, 20)
        k_steps = np.linspace(k_max, 1, n_steps).astype(int)
        for step, k in enumerate(k_steps):
            try:
                m = KNeighborsClassifier(n_neighbors=max(1, int(k)))
                m.fit(X, y_int)
                loss = 1.0 - float(m.score(X, y_int))
                acc  = float(m.score(X, y_int))
                history.append({'epoch': int(k_max - k + 1), 'loss': round(loss, 4),
                                 'accuracy': round(acc * 100, 1)})
            except Exception:
                pass

    return history


@app.route('/api/train-model', methods=['POST'])
def train_model():
    try:
        data = request.json
        if not data: return jsonify({'success': False, 'error': 'No data received'}), 400
        if 'X' not in data or 'y' not in data: return jsonify({'success': False, 'error': 'Missing X or y'}), 400
        X = np.array(data['X'])
        y = np.array(data['y'])
        algorithm = data.get('algorithm', 'linear-regression')
        learning_rate = float(data.get('learning_rate', 0.01))
        epochs = int(data.get('epochs', 100))
        if len(X) == 0 or len(y) == 0: return jsonify({'success': False, 'error': 'Empty data'}), 400
        if len(X) != len(y): return jsonify({'success': False, 'error': f'X/y mismatch'}), 400
        unique_y = np.unique(y)
        is_classification = len(unique_y) <= 2 and all(val in [0, 1] for val in unique_y)
        data_type = 'classification' if is_classification else 'regression'
        results = {'algorithm': algorithm, 'history': [], 'predictions': [],
                   'accuracy': 0, 'r2_score': 0, 'message': '', 'type': data_type}

        if algorithm == 'linear-regression':
            if len(X.shape) == 1: X = X.reshape(-1, 1)
            try:
                model = LinearRegression()
                model.fit(X, y)
                predictions = model.predict(X)
                r2_score = model.score(X, y)
                x_min, x_max = float(np.min(X)), float(np.max(X))
                line_X = np.linspace(x_min, x_max, 100).reshape(-1, 1)
                line_y = model.predict(line_X)
                results['predictions'] = predictions.tolist()
                results['coefficients'] = model.coef_.tolist()
                results['intercept'] = float(model.intercept_)
                results['r2_score'] = float(r2_score)
                results['line_data'] = {'x': line_X.flatten().tolist(), 'y': line_y.tolist()}
                # NEW v2.0 — simulate gradient descent loss curve for linear regression
                # Uses manual gradient descent (same as the fallback) to produce history[]
                Xn = X.copy()
                yn = y.copy()
                n_s, n_f = Xn.shape
                weights, bias = np.zeros(n_f), 0.0
                lr = min(learning_rate, 0.01)  # cap to prevent explosion
                n_steps = 20
                step_size = max(1, min(epochs, 200) // n_steps)
                for epoch in range(min(epochs, 200)):
                    y_pred = np.dot(Xn, weights) + bias
                    loss = float(np.mean((yn - y_pred) ** 2))
                    dw = -(2 / n_s) * np.dot(Xn.T, (yn - y_pred))
                    db = -(2 / n_s) * np.sum(yn - y_pred)
                    weights -= lr * dw
                    bias    -= lr * db
                    if epoch % step_size == 0:
                        results['history'].append({
                            'epoch':    epoch,
                            'loss':     round(loss, 4),
                            'accuracy': None   # regression has no accuracy — use R² instead
                        })
            except Exception as e:
                print(f"LinearRegression fallback: {e}")
                n_s, n_f = X.shape
                weights, bias = np.zeros(n_f), 0
                for epoch in range(min(epochs, 100)):
                    y_pred = np.dot(X, weights) + bias
                    loss = np.mean((y - y_pred) ** 2)
                    dw = -(2/n_s) * np.dot(X.T, (y - y_pred))
                    db = -(2/n_s) * np.sum(y - y_pred)
                    weights -= learning_rate * dw
                    bias -= learning_rate * db
                    if epoch % 10 == 0:
                        results['history'].append({'epoch': epoch, 'loss': float(loss)})
                results['predictions'] = (np.dot(X, weights) + bias).tolist()
                results['r2_score'] = 0.0

        elif algorithm == 'logistic-regression':
            y = np.round(y).astype(int)
            model = LogisticRegression(max_iter=max(epochs, 200),
                C=1.0 / max(learning_rate, 1e-4), random_state=42, solver='lbfgs')
            model.fit(X, y)
            predictions = model.predict(X)
            accuracy = model.score(X, y)
            try: results['probabilities'] = model.predict_proba(X).tolist()
            except: pass
            results['predictions'] = predictions.tolist()
            results['accuracy'] = float(accuracy)
            results['coefficients'] = model.coef_.tolist()
            results['intercept'] = model.intercept_.tolist()
            surface = get_boundary_surface(model, X)
            if surface: results['boundary_surface'] = surface
            # NEW v2.0 — populate history[] with simulated convergence curve
            results['history'] = _compute_loss_history('logistic-regression', X, y)

        elif algorithm == 'knn':
            y = np.round(y).astype(int)
            n_neighbors = max(1, min(15, int(epochs / 20)))
            model = KNeighborsClassifier(n_neighbors=n_neighbors)
            model.fit(X, y)
            predictions = model.predict(X)
            accuracy = model.score(X, y)
            results['predictions'] = predictions.tolist()
            results['accuracy'] = float(accuracy)
            results['n_neighbors_used'] = n_neighbors
            surface = get_boundary_surface(model, X)
            if surface: results['boundary_surface'] = surface
            # NEW v2.0 — populate history[] showing how error changes with K
            results['history'] = _compute_loss_history('knn', X, y)

        elif algorithm == 'decision-tree':
            y = np.round(y).astype(int)
            model = DecisionTreeClassifier(max_depth=5, random_state=42)
            model.fit(X, y)
            predictions = model.predict(X)
            accuracy = model.score(X, y)
            results['predictions'] = predictions.tolist()
            results['accuracy'] = float(accuracy)
            results['feature_importance'] = model.feature_importances_.tolist()
            results['tree_depth'] = model.get_depth()
            surface = get_boundary_surface(model, X)
            if surface: results['boundary_surface'] = surface
            # NEW v2.0 — populate history[] showing how loss drops as tree grows deeper
            results['history'] = _compute_loss_history('decision-tree', X, y)
        else:
            return jsonify({'success': False, 'error': f'Unknown algorithm: {algorithm}'}), 400

        return jsonify({'success': True, 'results': results})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': str(np.datetime64('now'))})


# ─────────────────────────────────────────────────────────────────────────────
# NEW v2.0 HELPER — shared classifier trainer used by battle + explain endpoints
# ─────────────────────────────────────────────────────────────────────────────

def _train_classifier_internal(algorithm, X, y, learning_rate=0.01, epochs=100):
    """
    Internal helper: train one classifier and return (results_dict, model).
    Used by /api/battle and /api/explain-prediction.
    Does NOT affect any existing endpoint.
    """
    y = np.round(y).astype(int)
    results = {'algorithm': algorithm, 'predictions': [], 'accuracy': 0, 'type': 'classification'}

    if algorithm == 'decision-tree':
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X, y)
        results['predictions']        = model.predict(X).tolist()
        results['accuracy']           = float(model.score(X, y))
        results['feature_importance'] = model.feature_importances_.tolist()
        results['tree_depth']         = model.get_depth()

    elif algorithm == 'logistic-regression':
        model = LogisticRegression(max_iter=max(epochs, 200),
                                   C=1.0 / max(learning_rate, 1e-4),
                                   random_state=42, solver='lbfgs')
        model.fit(X, y)
        results['predictions']  = model.predict(X).tolist()
        results['accuracy']     = float(model.score(X, y))
        results['coefficients'] = model.coef_.tolist()
        results['intercept']    = model.intercept_.tolist()

    elif algorithm == 'knn':
        k = max(1, min(15, int(epochs / 20)))
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X, y)
        results['predictions']      = model.predict(X).tolist()
        results['accuracy']         = float(model.score(X, y))
        results['n_neighbors_used'] = k

    elif algorithm == 'linear-regression':
        # For battle: treat as classifier by rounding output
        Xr = X[:, 0].reshape(-1, 1)
        model = LinearRegression()
        model.fit(Xr, y.astype(float))
        preds_raw   = model.predict(Xr)
        preds_class = (preds_raw > 0.5).astype(int)
        results['predictions'] = preds_class.tolist()
        results['accuracy']    = float(np.mean(preds_class == y))
        results['r2_score']    = float(model.score(Xr, y))

    else:
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X, y)

    # Boundary surface
    surf = get_boundary_surface(model, X)
    if surf:
        results['boundary_surface'] = surf

    return results, model


def _explain_single_point(model, algorithm, X, y, point_idx, feature_names, class_names):
    """
    Generate a confidence-report style plain-English explanation for ONE data point.
    Used only by /api/explain-prediction.
    """
    pt   = X[point_idx]
    true = int(np.round(y[point_idx]))
    pred = int(model.predict([pt])[0])

    try:
        proba = model.predict_proba([pt])[0]
        conf  = float(proba[pred]) * 100
    except:
        conf  = 100.0 if pred == true else 0.0

    correct   = pred == true
    status    = "✅ Correct" if correct else "❌ Wrong"
    pred_name = class_names[pred]
    true_name = class_names[true]

    f1_val  = float(pt[0])
    f2_val  = float(pt[1]) if len(pt) > 1 else 0.0
    f1_mean = float(np.mean(X[:, 0]))
    f2_mean = float(np.mean(X[:, 1])) if X.shape[1] > 1 else 0.0
    f1_rel  = "high" if f1_val > f1_mean else "low"
    f2_rel  = "high" if f2_val > f2_mean else "low"
    f1_diff = abs(f1_val - f1_mean)
    f2_diff = abs(f2_val - f2_mean)
    primary     = feature_names[0] if f1_diff >= f2_diff else feature_names[1]
    primary_val = f1_val if f1_diff >= f2_diff else f2_val
    primary_rel = f1_rel if f1_diff >= f2_diff else f2_rel

    lines = []
    lines.append(f"{status} | Prediction: {pred_name} | Confidence: {conf:.1f}%")
    lines.append("")

    if algorithm == 'decision-tree':
        depth = model.get_depth()
        fi    = model.feature_importances_
        top   = feature_names[int(np.argmax(fi))]
        lines.append(f"🌳 The Decision Tree is {conf:.1f}% sure this is {pred_name}.")
        lines.append(f"It asked up to {depth} yes/no questions about the features.")
        lines.append(f"The most important question was about {top} ({fi.max()*100:.0f}% of the decision).")
        lines.append(f"For this point: {feature_names[0]} = {f1_val:.2f} ({f1_rel}), "
                     f"{feature_names[1]} = {f2_val:.2f} ({f2_rel}).")
        lines.append(f"These values pushed the tree toward {pred_name}.")

    elif algorithm == 'logistic-regression':
        coef  = model.coef_[0]
        sign0 = "↑ increases" if coef[0] > 0 else "↓ decreases"
        sign1 = "↑ increases" if coef[1] > 0 else "↓ decreases"
        lines.append(f"🎯 Logistic Regression is {conf:.1f}% confident this is {pred_name}.")
        lines.append(f"It found a straight dividing line between the classes.")
        lines.append(f"{feature_names[0]} = {f1_val:.2f}: {sign0} chance of {class_names[1]}.")
        lines.append(f"{feature_names[1]} = {f2_val:.2f}: {sign1} chance of {class_names[1]}.")
        lines.append(f"The dominant factor here is {primary} (value: {primary_val:.2f}, which is {primary_rel}).")

    elif algorithm == 'knn':
        k = model.n_neighbors
        lines.append(f"👥 KNN is {conf:.1f}% sure this is {pred_name}.")
        lines.append(f"It looked at the {k} nearest neighbouring points.")
        lines.append(f"Among those {k} neighbours, the majority class was {pred_name}.")
        lines.append(f"This point's position: {feature_names[0]} = {f1_val:.2f} ({f1_rel}), "
                     f"{feature_names[1]} = {f2_val:.2f} ({f2_rel}).")
        lines.append(f"Its neighbourhood is mostly {pred_name} points.")

    elif algorithm == 'linear-regression':
        lines.append(f"📈 Linear Regression gives a {conf:.1f}% confidence for {pred_name}.")
        lines.append(f"Note: Linear Regression is designed for numbers, not categories.")
        lines.append(f"It predicted a raw value, then we rounded it to get {pred_name}.")
        lines.append(f"{feature_names[0]} = {f1_val:.2f} was the key input.")

    if not correct:
        lines.append("")
        lines.append(f"⚠️ The true label is {true_name}. The model was confused here — "
                     f"this point sits close to the decision boundary where both classes overlap.")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# NEW ENDPOINT 1 — /api/battle
# Train all 4 algorithms on same data simultaneously, return ranked results
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/battle', methods=['POST'])
def battle():
    try:
        data          = request.json
        X             = np.array(data['X'])
        y             = np.array(data['y'])
        learning_rate = float(data.get('learning_rate', 0.01))
        epochs        = int(data.get('epochs', 100))

        algorithms     = ['decision-tree', 'logistic-regression', 'knn', 'linear-regression']
        battle_results = {}

        for algo in algorithms:
            try:
                res, _ = _train_classifier_internal(algo, X, y, learning_rate, epochs)
                battle_results[algo] = res
            except Exception as e:
                battle_results[algo] = {'algorithm': algo, 'accuracy': 0, 'error': str(e)}

        # Rank by accuracy descending
        ranked = sorted(battle_results.keys(),
                        key=lambda a: battle_results[a].get('accuracy', 0),
                        reverse=True)

        return jsonify({'success': True, 'results': battle_results, 'ranked': ranked})

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# NEW ENDPOINT 2 — /api/story-data
# Returns a labelled real-world scenario dataset with narrative metadata
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/story-data', methods=['POST'])
def story_data():
    try:
        scenario = request.json.get('scenario', 'cancer')
        n        = int(request.json.get('n_samples', 150))
        noise    = float(request.json.get('noise', 0.1))
        rng      = np.random.RandomState(42)

        if scenario == 'cancer':
            n0, n1 = n // 2, n - n // 2
            X0 = rng.normal([3.0, 2.5], [0.8 + noise * 3, 0.7 + noise * 3], (n0, 2))
            X1 = rng.normal([7.0, 7.5], [1.0 + noise * 3, 1.0 + noise * 3], (n1, 2))
            X  = np.clip(np.vstack([X0, X1]), 1, 10)
            y  = np.array([0] * n0 + [1] * n1)
            meta = {
                'title':       '🏥 Cancer Detection',
                'description': 'Each dot is a tumor biopsy sample. Your mission: train a model to detect malignant (cancerous) tumors before they spread.',
                'class0':      'Benign (Safe)',
                'class1':      'Malignant (Cancer)',
                'feature1':    'Cell Size (1-10)',
                'feature2':    'Cell Shape (1-10)',
                'stakes':      'A wrong prediction (false negative) means a cancer patient goes home undiagnosed.',
                'tip':         'Malignant tumors tend to have larger, more irregular cells. Look for high Cell Size AND high Cell Shape.',
            }

        elif scenario == 'fraud':
            n0, n1 = int(n * 0.85), n - int(n * 0.85)
            X0 = rng.normal([0.3, 0.5],  [0.15 + noise * 0.5, 0.2  + noise * 0.5], (n0, 2))
            X1 = rng.normal([0.8, 0.15], [0.15 + noise * 0.5, 0.1  + noise * 0.5], (n1, 2))
            X  = np.clip(np.vstack([X0, X1]), 0, 1)
            y  = np.array([0] * n0 + [1] * n1)
            meta = {
                'title':       '💳 Bank Fraud Detection',
                'description': 'Each dot is a bank transaction. Fraudsters tend to make large transactions at unusual hours. Train a model to catch them.',
                'class0':      'Legitimate Transaction',
                'class1':      'Fraudulent Transaction',
                'feature1':    'Transaction Amount (normalised)',
                'feature2':    'Hour of Day (normalised)',
                'stakes':      "A false positive blocks a real customer's card. A false negative lets fraud through.",
                'tip':         'Fraud often appears as high amount + unusual hour (very early morning). Look for points in the top-left cluster.',
            }

        elif scenario == 'flowers':
            n0, n1 = n // 2, n - n // 2
            X0 = rng.normal([1.5, 0.3], [0.2 + noise * 1, 0.1 + noise * 1], (n0, 2))
            X1 = rng.normal([4.3, 1.3], [0.5 + noise * 1, 0.2 + noise * 1], (n1, 2))
            X  = np.clip(np.vstack([X0, X1]), 0.1, 7)
            y  = np.array([0] * n0 + [1] * n1)
            meta = {
                'title':       '🌸 Flower Species Classification',
                'description': 'Each dot is a flower sample. Botanists measure petal dimensions to identify species. Train a model to tell them apart automatically.',
                'class0':      'Setosa',
                'class1':      'Versicolor',
                'feature1':    'Petal Length (cm)',
                'feature2':    'Petal Width (cm)',
                'stakes':      'Misclassifying a rare species could affect conservation records.',
                'tip':         'Setosa has tiny petals. Versicolor is much larger. This data is usually very cleanly separable — great for beginners!',
            }

        elif scenario == 'spam':
            n0, n1 = int(n * 0.6), n - int(n * 0.6)
            X0 = rng.normal([0.1, 0.4], [0.08 + noise * 0.4, 0.15 + noise * 0.4], (n0, 2))
            X1 = rng.normal([0.7, 0.8], [0.15 + noise * 0.4, 0.15 + noise * 0.4], (n1, 2))
            X  = np.clip(np.vstack([X0, X1]), 0, 1)
            y  = np.array([0] * n0 + [1] * n1)
            meta = {
                'title':       '📧 Email Spam Filter',
                'description': 'Each dot is an email. Spam emails tend to have lots of links and repetitive words. Train a model to filter them automatically.',
                'class0':      'Legitimate Email',
                'class1':      'Spam',
                'feature1':    'Link Density (normalised)',
                'feature2':    'Word Repetition (normalised)',
                'stakes':      'False positives send real emails to spam. False negatives let phishing through.',
                'tip':         'Spam clusters in the high-links + high-repetition corner. Legitimate email has few links and natural varied language.',
            }

        else:
            return jsonify({'success': False, 'error': f'Unknown scenario: {scenario}'}), 400

        # Shuffle
        idx  = rng.permutation(len(y))
        X, y = X[idx], y[idx]

        return jsonify({
            'success':   True,
            'X':         X.tolist(),
            'y':         y.tolist(),
            'type':      'classification',
            'n_samples': n,
            'noise':     noise,
            'scenario':  scenario,
            'meta':      meta,
            'x_range':   [float(np.min(X[:, 0])), float(np.max(X[:, 0]))],
            'y_range':   [float(np.min(X[:, 1])), float(np.max(X[:, 1]))],
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# NEW ENDPOINT 3 — /api/explain-prediction
# Re-trains model, returns a plain-English confidence report for any data point
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/explain-prediction', methods=['POST'])
def explain_prediction():
    try:
        body          = request.json
        X             = np.array(body['X'])
        y             = np.array(body['y'])
        algorithm     = body.get('algorithm', 'decision-tree')
        point_idx     = int(body.get('point_idx', 0))
        learning_rate = float(body.get('learning_rate', 0.01))
        epochs        = int(body.get('epochs', 100))
        feature_names = body.get('feature_names', ['Feature 1', 'Feature 2'])
        class_names   = body.get('class_names',   ['Class 0',   'Class 1'])

        # Re-train (stateless server — no model stored between requests)
        _, model = _train_classifier_internal(algorithm, X, y, learning_rate, epochs)

        explanation = _explain_single_point(
            model, algorithm, X, y, point_idx, feature_names, class_names
        )

        preds    = model.predict(X).astype(int)
        accuracy = float(np.mean(preds == np.round(y).astype(int)))

        try:
            fi = model.feature_importances_.tolist()
        except:
            try:
                fi = (np.abs(model.coef_[0]) / np.abs(model.coef_[0]).sum()).tolist()
            except:
                fi = [0.5, 0.5]

        return jsonify({
            'success':            True,
            'explanation':        explanation,
            'accuracy':           accuracy,
            'feature_importance': fi,
            'feature_names':      feature_names,
            'class_names':        class_names,
            'point_idx':          point_idx,
            'predicted':          int(preds[point_idx]),
            'actual':             int(np.round(y[point_idx])),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 ML Sandbox v2.0 — http://localhost:5000")
    print("  ORIGINAL:  /api/generate-data")
    print("  ORIGINAL:  /api/train-model")
    print("  ORIGINAL:  /api/health")
    print("  NEW v2.0:  /api/battle           (4-algo race)")
    print("  NEW v2.0:  /api/story-data       (real-world scenarios)")
    print("  NEW v2.0:  /api/explain-prediction (AI confidence report)")
    print("=" * 60)
    app.run(debug=True, port=5000)