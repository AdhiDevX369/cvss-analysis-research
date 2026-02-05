"""
CVSS v3.1 Base Score Predictor Module
=====================================
A reusable module to predict CVSS Base Scores using a trained MLR model.

Usage:
    from cvss_predictor import CVSSPredictor
    
    predictor = CVSSPredictor()
    score = predictor.predict(
        attack_vector='NETWORK',
        attack_complexity='LOW',
        privileges_required='NONE',
        user_interaction='NONE',
        scope='UNCHANGED',
        confidentiality_impact='HIGH',
        integrity_impact='HIGH',
        availability_impact='HIGH'
    )
    print(f"Score: {score}")
"""

import pandas as pd
import numpy as np
import pickle
import os

class CVSSPredictor:
    """
    CVSS v3.1 Base Score Predictor using Multiple Linear Regression.
    
    Attributes:
        model: Trained LinearRegression model
        feature_columns: List of one-hot encoded feature names
    """
    
    # Valid values for each metric
    VALID_ATTACK_VECTOR = ['NETWORK', 'ADJACENT_NETWORK', 'LOCAL', 'PHYSICAL']
    VALID_ATTACK_COMPLEXITY = ['LOW', 'HIGH']
    VALID_PRIVILEGES_REQUIRED = ['NONE', 'LOW', 'HIGH']
    VALID_USER_INTERACTION = ['NONE', 'REQUIRED']
    VALID_SCOPE = ['UNCHANGED', 'CHANGED']
    VALID_IMPACT = ['NONE', 'LOW', 'HIGH']
    
    def __init__(self, model_path=None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to saved model pickle file. If None, trains a new model.
        """
        self.categorical_features = [
            'attackVector', 'attackComplexity', 'privilegesRequired',
            'userInteraction', 'scope', 'confidentialityImpact',
            'integrityImpact', 'availabilityImpact'
        ]
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
        else:
            self._train_model()
    
    def _train_model(self):
        """Train the model on the CVE dataset."""
        from sklearn.linear_model import LinearRegression
        
        # Find data file
        data_paths = ['data/data.csv', '../data/data.csv', 'data.csv']
        df = None
        for path in data_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                break
        
        if df is None:
            raise FileNotFoundError("Could not find data.csv file")
        
        X = df[self.categorical_features].copy()
        y = df['baseScore'].copy()
        
        # One-Hot Encode
        X_encoded = pd.get_dummies(X, columns=self.categorical_features, drop_first=True)
        
        # Train
        self.model = LinearRegression()
        self.model.fit(X_encoded, y)
        self.feature_columns = X_encoded.columns.tolist()
        
        print(f"Model trained on {len(df):,} CVE records (R²: {self.model.score(X_encoded, y):.4f})")
    
    def predict(self, attack_vector, attack_complexity, privileges_required,
                user_interaction, scope, confidentiality_impact,
                integrity_impact, availability_impact):
        """
        Predict CVSS v3.1 Base Score.
        
        Args:
            attack_vector: 'NETWORK', 'ADJACENT_NETWORK', 'LOCAL', or 'PHYSICAL'
            attack_complexity: 'LOW' or 'HIGH'
            privileges_required: 'NONE', 'LOW', or 'HIGH'
            user_interaction: 'NONE' or 'REQUIRED'
            scope: 'UNCHANGED' or 'CHANGED'
            confidentiality_impact: 'NONE', 'LOW', or 'HIGH'
            integrity_impact: 'NONE', 'LOW', or 'HIGH'
            availability_impact: 'NONE', 'LOW', or 'HIGH'
        
        Returns:
            float: Predicted Base Score (0.0 - 10.0)
        """
        # Validate inputs
        av = attack_vector.upper()
        ac = attack_complexity.upper()
        pr = privileges_required.upper()
        ui = user_interaction.upper()
        s = scope.upper()
        c = confidentiality_impact.upper()
        i = integrity_impact.upper()
        a = availability_impact.upper()
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'attackVector': av,
            'attackComplexity': ac,
            'privilegesRequired': pr,
            'userInteraction': ui,
            'scope': s,
            'confidentialityImpact': c,
            'integrityImpact': i,
            'availabilityImpact': a
        }])
        
        # One-hot encode
        input_encoded = pd.get_dummies(input_data, columns=self.categorical_features, drop_first=False)
        
        # Align with training columns
        for col in self.feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        
        input_encoded = input_encoded[self.feature_columns]
        
        # Predict and clamp
        prediction = self.model.predict(input_encoded)[0]
        return round(np.clip(prediction, 0.0, 10.0), 1)
    
    def predict_with_severity(self, **kwargs):
        """
        Predict score and return both score and severity level.
        
        Returns:
            dict: {'score': float, 'severity': str}
        """
        score = self.predict(**kwargs)
        
        if score == 0:
            severity = 'NONE'
        elif score < 4:
            severity = 'LOW'
        elif score < 7:
            severity = 'MEDIUM'
        elif score < 9:
            severity = 'HIGH'
        else:
            severity = 'CRITICAL'
        
        return {'score': score, 'severity': severity}
    
    def predict_batch(self, input_csv, output_csv='predictions.csv'):
        """
        Predict scores for multiple vulnerabilities from CSV.
        
        Args:
            input_csv: Path to input CSV with metric columns
            output_csv: Path to save results
        
        Returns:
            pd.DataFrame: Results with predicted scores
        """
        df = pd.read_csv(input_csv)
        
        predictions = []
        for _, row in df.iterrows():
            score = self.predict(
                row['attackVector'],
                row['attackComplexity'],
                row['privilegesRequired'],
                row['userInteraction'],
                row['scope'],
                row['confidentialityImpact'],
                row['integrityImpact'],
                row['availabilityImpact']
            )
            predictions.append(score)
        
        df['Predicted_BaseScore'] = predictions
        df.to_csv(output_csv, index=False)
        print(f"Predictions saved to: {output_csv}")
        
        return df
    
    def save(self, path='cvss_model.pkl'):
        """Save the model to a pickle file."""
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_columns': self.feature_columns,
                'categorical_features': self.categorical_features
            }, f)
        print(f"Model saved to: {path}")
    
    def load(self, path='cvss_model.pkl'):
        """Load the model from a pickle file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_columns = data['feature_columns']
            self.categorical_features = data['categorical_features']
        print(f"Model loaded from: {path}")
    
    def predict_from_vector(self, vector_string):
        """
        Predict score from CVSS v3.1 vector string.
        
        Args:
            vector_string: CVSS vector like "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"
                          or just "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"
        
        Returns:
            dict: {'score': float, 'severity': str, 'metrics': dict}
        
        Example:
            >>> predictor.predict_from_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
            {'score': 9.8, 'severity': 'CRITICAL', 'metrics': {...}}
        """
        # Metric value mappings
        AV_MAP = {'N': 'NETWORK', 'A': 'ADJACENT_NETWORK', 'L': 'LOCAL', 'P': 'PHYSICAL'}
        AC_MAP = {'L': 'LOW', 'H': 'HIGH'}
        PR_MAP = {'N': 'NONE', 'L': 'LOW', 'H': 'HIGH'}
        UI_MAP = {'N': 'NONE', 'R': 'REQUIRED'}
        S_MAP = {'U': 'UNCHANGED', 'C': 'CHANGED'}
        CIA_MAP = {'N': 'NONE', 'L': 'LOW', 'H': 'HIGH'}
        
        # Remove CVSS:3.x/ prefix if present
        vector = vector_string.upper()
        if vector.startswith('CVSS:'):
            vector = '/'.join(vector.split('/')[1:])
        
        # Parse metrics
        metrics = {}
        for part in vector.split('/'):
            if ':' in part:
                key, val = part.split(':')
                metrics[key] = val
        
        # Map to full names
        parsed = {
            'attack_vector': AV_MAP.get(metrics.get('AV', 'N'), 'NETWORK'),
            'attack_complexity': AC_MAP.get(metrics.get('AC', 'L'), 'LOW'),
            'privileges_required': PR_MAP.get(metrics.get('PR', 'N'), 'NONE'),
            'user_interaction': UI_MAP.get(metrics.get('UI', 'N'), 'NONE'),
            'scope': S_MAP.get(metrics.get('S', 'U'), 'UNCHANGED'),
            'confidentiality_impact': CIA_MAP.get(metrics.get('C', 'N'), 'NONE'),
            'integrity_impact': CIA_MAP.get(metrics.get('I', 'N'), 'NONE'),
            'availability_impact': CIA_MAP.get(metrics.get('A', 'N'), 'NONE'),
        }
        
        # Get prediction
        result = self.predict_with_severity(**parsed)
        result['metrics'] = parsed
        result['vector'] = vector_string
        
        return result


# Quick usage when running directly
if __name__ == '__main__':
    predictor = CVSSPredictor()
    
    # Save model for reuse
    predictor.save('cvss_model.pkl')
    
    # Demo predictions
    print("\n" + "="*60)
    print("DEMO PREDICTIONS")
    print("="*60)
    
    examples = [
        ("Critical RCE", dict(
            attack_vector='NETWORK', attack_complexity='LOW',
            privileges_required='NONE', user_interaction='NONE',
            scope='UNCHANGED', confidentiality_impact='HIGH',
            integrity_impact='HIGH', availability_impact='HIGH'
        )),
        ("Local Privilege Escalation", dict(
            attack_vector='LOCAL', attack_complexity='HIGH',
            privileges_required='LOW', user_interaction='NONE',
            scope='UNCHANGED', confidentiality_impact='HIGH',
            integrity_impact='HIGH', availability_impact='NONE'
        )),
        ("XSS Attack", dict(
            attack_vector='NETWORK', attack_complexity='LOW',
            privileges_required='NONE', user_interaction='REQUIRED',
            scope='CHANGED', confidentiality_impact='LOW',
            integrity_impact='LOW', availability_impact='NONE'
        )),
    ]
    
    for name, params in examples:
        result = predictor.predict_with_severity(**params)
        print(f"{name}: {result['score']} ({result['severity']})")
