import numpy as np
import pandas as pd
import math
from flask import Flask, render_template_string, request, jsonify, send_file
import plotly.graph_objects as go
import json
import traceback
import io
import base64
from datetime import datetime
import os
from scipy.linalg import eigh

app = Flask(__name__)

# ============================================================================
# AFD CLASS
# ============================================================================

class AFD:
    """
    Analyse Factorielle Discriminante (AFD) / Linear Discriminant Analysis (LDA)
    """
    
    def __init__(self):
        self.W = None          # Within-class scatter matrix
        self.B = None          # Between-class scatter matrix
        self.W_inv_B = None    # W⁻¹B matrix
        self.eigenvalues = None
        self.eigenvectors = None
        self.explained_variance_ratio = None
        self.axes = None       # Selected discriminant axes
        self.class_means = None
        self.global_mean = None
        self.max_axes = None
        self.classes = None
        
    def fit(self, X, y):
        """
        Fit the AFD model.
        
        Parameters:
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,)
            Target labels (class groups)
        """
        X = np.array(X, dtype=float)
        y = np.array(y)
        n_samples, n_features = X.shape
        classes = np.unique(y)
        n_classes = len(classes)
        self.classes = classes.tolist()
        
        # 1. Calculate global mean
        self.global_mean = np.mean(X, axis=0)
        
        # 2. Calculate within-class scatter matrix W
        self.W = np.zeros((n_features, n_features))
        self.class_means = {}
        
        for c in classes:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            self.class_means[str(c)] = mean_c
            
            # Center the data for this class
            X_c_centered = X_c - mean_c
            # Accumulate within-class scatter
            self.W += X_c_centered.T @ X_c_centered
        
        # 3. Calculate between-class scatter matrix B
        self.B = np.zeros((n_features, n_features))
        
        for c in classes:
            X_c = X[y == c]
            n_c = len(X_c)
            mean_c = self.class_means[str(c)]
            # Difference between class mean and global mean
            diff = (mean_c - self.global_mean).reshape(-1, 1)
            self.B += n_c * (diff @ diff.T)
        
        # 4. Calculate W⁻¹B
        reg = 1e-6 * np.trace(self.W) / n_features if n_features > 0 else 1e-6
        W_reg = self.W + reg * np.eye(n_features)
        self.W_inv_B = np.linalg.solve(W_reg, self.B)
        
        # 5. Solve eigenvalue problem: solve W⁻¹B * a = λ * a
        try:
            self.eigenvalues, self.eigenvectors = np.linalg.eig(self.W_inv_B)
            self.eigenvalues = np.real(self.eigenvalues)
            self.eigenvectors = np.real(self.eigenvectors)
        except np.linalg.LinAlgError:
            # Fallback: use generalized eigenvalue problem
            try:
                self.eigenvalues, self.eigenvectors = eigh(self.B, W_reg)
            except:
                W_inv = np.linalg.pinv(W_reg)
                M = W_inv @ self.B
                self.eigenvalues, self.eigenvectors = np.linalg.eig(M)
                self.eigenvalues = np.real(self.eigenvalues)
                self.eigenvectors = np.real(self.eigenvectors)
        
        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(self.eigenvalues)[::-1]
        self.eigenvalues = self.eigenvalues[idx]
        self.eigenvectors = self.eigenvectors[:, idx]
        
        # Filter out near-zero eigenvalues
        valid_idx = self.eigenvalues > 1e-10
        self.eigenvalues = self.eigenvalues[valid_idx]
        self.eigenvectors = self.eigenvectors[:, valid_idx]
        
        # Calculate explained variance ratio (percentage of separation)
        total = np.sum(self.eigenvalues)
        self.explained_variance_ratio = self.eigenvalues / total if total > 0 else np.zeros_like(self.eigenvalues)
        
        # Maximum number of discriminative axes is min(n_classes - 1, n_features)
        self.max_axes = min(n_classes - 1, n_features, len(self.eigenvalues))
        self.max_axes = max(1, self.max_axes)
        
        # Select only the top axes
        self.eigenvalues = self.eigenvalues[:self.max_axes]
        self.eigenvectors = self.eigenvectors[:, :self.max_axes]
        
        # Normalize axes
        self.axes = self.eigenvectors.copy()
        for i in range(self.max_axes):
            norm = np.linalg.norm(self.axes[:, i])
            if norm > 0:
                self.axes[:, i] = self.axes[:, i] / norm
        
        return self
    
    def transform(self, X):
        """
        Project data onto discriminant axes.
        """
        X = np.array(X, dtype=float)
        return X @ self.axes
    
    def get_centroids_projected(self):
        """Get projected centroids of each class"""
        centroids_proj = {}
        for label, mean in self.class_means.items():
            centroids_proj[label] = (mean @ self.axes).tolist()
        return centroids_proj
    
    def get_diagonal_matrix(self):
        """Get diagonal matrix of eigenvalues"""
        if self.eigenvalues is None:
            return None
        return np.diag(self.eigenvalues)


# ============================================================================
# HTML TEMPLATE (Version complète avec AFD)
# ============================================================================

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="fr" dir="ltr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analyse Factorielle - ACP & AFD Dashboard Pro</title>
    <script src="https://cdn.plot.ly/plotly-2.24.1.min.js"></script>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        :root {
            --3d-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.3);
            --3d-shadow-hover: 0 20px 40px -5px rgba(0, 0, 0, 0.4);
            --3d-transform: translateY(-2px);
            --3d-transform-hover: translateY(-5px);
            --inner-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.1);
            --bevel-light: inset 1px 1px 1px rgba(255, 255, 255, 0.2);
            --bevel-dark: inset -1px -1px 1px rgba(0, 0, 0, 0.1);
            
            --sidebar-bg: linear-gradient(180deg, #1e3a5f 0%, #152642 100%);
            --sidebar-collapsed: 80px;
            --sidebar-expanded: 260px;
            --sidebar-width: var(--sidebar-expanded);
            
            --bg-light: #e8ecf1;
            --bg-white: #ffffff;
            --bg-card: linear-gradient(145deg, #ffffff 0%, #f5f7fa 100%);
            
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --accent-gold: #f59e0b;
            --accent-success: #10b981;
            --accent-danger: #ef4444;
            
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --text-light: #ffffff;
            
            --glass-bg: rgba(255, 255, 255, 0.7);
            --glass-border: rgba(255, 255, 255, 0.3);
            
            --border-radius-sm: 16px;
            --border-radius-md: 24px;
            --border-radius-lg: 32px;
            
            --stat-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }

        [data-theme="dark"] {
            --bg-light: #0f172a;
            --bg-white: #1e293b;
            --bg-card: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
            
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            
            --glass-bg: rgba(30, 41, 59, 0.7);
            --glass-border: rgba(255, 255, 255, 0.1);
            
            --3d-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5);
            --3d-shadow-hover: 0 20px 40px -5px rgba(0, 0, 0, 0.6);
        }

        [data-color="blue"] {
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --stat-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        [data-color="green"] {
            --accent-primary: #10b981;
            --accent-secondary: #059669;
            --stat-gradient: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }
        [data-color="orange"] {
            --accent-primary: #f59e0b;
            --accent-secondary: #d97706;
            --stat-gradient: linear-gradient(135deg, #f12711 0%, #f5af19 100%);
        }
        [data-color="pink"] {
            --accent-primary: #ec4899;
            --accent-secondary: #db2777;
            --stat-gradient: linear-gradient(135deg, #ec008c 0%, #fc6767 100%);
        }
        [data-color="cyan"] {
            --accent-primary: #06b6d4;
            --accent-secondary: #0891b2;
            --stat-gradient: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Inter', sans-serif;
        }

        body {
            background: var(--bg-light);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            overflow-x: hidden;
        }

        .top-controls {
            position: fixed;
            top: 20px;
            right: 30px;
            display: flex;
            gap: 12px;
            z-index: 1000;
        }

        .control-btn {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            border: none;
            background: var(--bg-card);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            color: var(--accent-primary);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
        }

        .control-btn:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }

        .control-btn:active {
            transform: translateY(0);
            box-shadow: var(--inner-shadow), var(--bevel-light);
        }

        .color-palette {
            position: absolute;
            top: 55px;
            right: 0;
            background: var(--glass-bg);
            backdrop-filter: blur(20px);
            border-radius: var(--border-radius-md);
            padding: 15px;
            box-shadow: var(--3d-shadow);
            border: 1px solid var(--glass-border);
            display: none;
            flex-direction: column;
            gap: 10px;
            min-width: 200px;
        }

        .color-palette.active {
            display: flex;
        }

        .color-item {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 10px;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.3s ease;
            background: rgba(255,255,255,0.1);
        }

        .color-item:hover {
            background: rgba(255,255,255,0.2);
            transform: translateX(5px);
        }

        .color-dot {
            width: 24px;
            height: 24px;
            border-radius: 50%;
            box-shadow: 0 4px 10px rgba(0,0,0,0.2);
        }

        .sidebar {
            position: fixed;
            left: 0;
            top: 0;
            width: var(--sidebar-width);
            height: 100vh;
            background: var(--sidebar-bg);
            padding: 30px 0;
            display: flex;
            flex-direction: column;
            z-index: 100;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 10px 0 30px rgba(0,0,0,0.2);
        }

        .sidebar.collapsed {
            width: var(--sidebar-collapsed);
        }

        .sidebar-toggle {
            position: absolute;
            right: -15px;
            top: 50%;
            transform: translateY(-50%);
            width: 30px;
            height: 60px;
            background: linear-gradient(180deg, #f59e0b 0%, #d97706 100%);
            border: none;
            border-radius: 0 12px 12px 0;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 14px;
            box-shadow: 5px 0 15px rgba(245, 158, 11, 0.4);
            transition: all 0.3s ease;
            z-index: 101;
        }

        .sidebar-toggle:hover {
            width: 35px;
            box-shadow: 8px 0 20px rgba(245, 158, 11, 0.6);
        }

        .sidebar.collapsed .sidebar-toggle i {
            transform: rotate(180deg);
        }

        .sidebar-header {
            text-align: center;
            padding: 0 20px 30px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 30px;
            transition: all 0.3s ease;
        }

        .sidebar.collapsed .sidebar-header {
            padding: 0 10px 20px;
        }

        .avatar {
            width: 70px;
            height: 70px;
            background: linear-gradient(135deg, rgba(255,255,255,0.2) 0%, rgba(255,255,255,0.05) 100%);
            border-radius: 50%;
            margin: 0 auto 15px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 28px;
            color: var(--text-light);
            box-shadow: 0 8px 20px rgba(0,0,0,0.2), inset 0 2px 4px rgba(255,255,255,0.2);
            border: 2px solid rgba(255,255,255,0.1);
            transition: all 0.3s ease;
        }

        .sidebar.collapsed .avatar {
            width: 50px;
            height: 50px;
            font-size: 20px;
        }

        .user-name, .user-email {
            transition: all 0.3s ease;
            white-space: nowrap;
            overflow: hidden;
        }

        .sidebar.collapsed .user-name,
        .sidebar.collapsed .user-email,
        .sidebar.collapsed .nav-section-title,
        .sidebar.collapsed .nav-link span {
            opacity: 0;
            width: 0;
            display: none;
        }

        .nav-menu {
            list-style: none;
            flex: 1;
            padding: 0 15px;
            overflow-y: auto;
            scrollbar-width: thin;
            scrollbar-color: rgba(255,255,255,0.3) transparent;
        }

        .nav-menu::-webkit-scrollbar {
            width: 6px;
        }

        .nav-menu::-webkit-scrollbar-track {
            background: transparent;
            margin: 10px;
        }

        .nav-menu::-webkit-scrollbar-thumb {
            background: rgba(255,255,255,0.3);
            border-radius: 10px;
        }

        .nav-menu::-webkit-scrollbar-thumb:hover {
            background: rgba(255,255,255,0.5);
        }

        .nav-section {
            margin-bottom: 25px;
            list-style: none;
        }

        .nav-section-title {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 2px;
            color: rgba(255,255,255,0.4);
            margin-bottom: 12px;
            padding-left: 15px;
            transition: all 0.3s ease;
        }

        .nav-item {
            margin-bottom: 8px;
            list-style: none;
        }

        .nav-link {
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 14px 18px;
            color: rgba(255,255,255,0.7);
            text-decoration: none;
            border-radius: 16px;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            background: transparent;
            border: 1px solid transparent;
            white-space: nowrap;
        }

        .nav-link:hover {
            background: rgba(255,255,255,0.1);
            color: #fff;
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }

        .nav-link.active {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.2) 0%, rgba(245, 158, 11, 0.1) 100%);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.3);
            box-shadow: 0 4px 20px rgba(245, 158, 11, 0.2);
        }

        .nav-icon {
            width: 24px;
            text-align: center;
            font-size: 18px;
            flex-shrink: 0;
        }

        .main-content {
            flex: 1;
            margin-left: var(--sidebar-width);
            padding: 40px;
            min-height: 100vh;
            background: var(--bg-light);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .sidebar.collapsed + .main-content {
            margin-left: var(--sidebar-collapsed);
        }

        .top-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 40px;
            padding: 25px 30px;
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
        }

        .page-title {
            font-size: 32px;
            font-weight: 800;
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 5px;
        }

        .page-subtitle {
            color: var(--text-secondary);
            font-size: 15px;
            font-weight: 500;
        }

        .btn-run {
            background: linear-gradient(135deg, var(--accent-gold) 0%, #d97706 100%);
            color: white;
            border: none;
            padding: 16px 32px;
            border-radius: var(--border-radius-sm);
            font-weight: 700;
            font-size: 15px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex;
            align-items: center;
            gap: 10px;
            box-shadow: 0 10px 25px rgba(245, 158, 11, 0.3), var(--bevel-light);
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .btn-run:hover {
            transform: var(--3d-transform-hover);
            box-shadow: 0 15px 35px rgba(245, 158, 11, 0.4), var(--bevel-light);
        }

        .btn-run:active {
            transform: translateY(0);
            box-shadow: var(--inner-shadow);
        }

        .card-3d {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }

        .card-3d::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            opacity: 0;
            transition: opacity 0.3s ease;
        }

        .card-3d:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }

        .card-3d:hover::before {
            opacity: 1;
        }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 25px;
            flex-wrap: wrap;
            gap: 15px;
        }

        .card-title {
            font-size: 20px;
            font-weight: 700;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .vars-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .var-card {
            background: var(--bg-card);
            border-radius: var(--border-radius-md);
            padding: 25px;
            cursor: pointer;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 2px solid transparent;
            text-align: center;
            position: relative;
            overflow: hidden;
        }

        .var-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: var(--stat-gradient);
            transform: scaleX(0);
            transition: transform 0.3s ease;
        }

        .var-card:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }

        .var-card:hover::before {
            transform: scaleX(1);
        }

        .var-card.active {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.1), var(--3d-shadow), var(--bevel-light);
        }

        .var-card.active::before {
            transform: scaleX(1);
        }

        .var-icon {
            width: 50px;
            height: 50px;
            border-radius: 16px;
            background: var(--stat-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 15px;
            font-size: 22px;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
        }

        .var-name {
            font-size: 18px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 5px;
        }

        .var-hint {
            font-size: 12px;
            color: var(--text-secondary);
            font-weight: 500;
        }

        .var-details-panel {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 30px;
            margin-top: 20px;
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            display: none;
            animation: slideDown 0.4s ease;
        }

        .var-details-panel.active {
            display: block;
        }

        @keyframes slideDown {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .var-details-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 25px;
            padding-bottom: 20px;
            border-bottom: 2px solid var(--glass-border);
        }

        .var-details-title {
            font-size: 20px;
            font-weight: 700;
            color: var(--accent-primary);
        }

        .var-details-close {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            border: none;
            background: var(--bg-light);
            color: var(--text-secondary);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s ease;
        }

        .var-details-close:hover {
            background: var(--accent-danger);
            color: white;
            transform: rotate(90deg);
        }

        .var-stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
        }

        .var-stat-card {
            background: var(--bg-light);
            border-radius: var(--border-radius-md);
            padding: 25px;
            text-align: center;
            box-shadow: var(--inner-shadow);
            transition: all 0.3s ease;
            border: 1px solid var(--glass-border);
        }

        .var-stat-card:hover {
            transform: translateY(-5px);
            box-shadow: var(--3d-shadow);
            background: var(--bg-card);
        }

        .var-stat-label {
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-secondary);
            margin-bottom: 12px;
        }

        .var-stat-value {
            font-size: 28px;
            font-weight: 800;
            color: var(--accent-primary);
            margin-bottom: 8px;
        }

        .var-stat-symbol {
            font-size: 14px;
            color: var(--text-secondary);
            font-weight: 600;
        }

        .stats-dashboard {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }

        .stat-dash-card {
            background: var(--bg-card);
            border-radius: var(--border-radius-md);
            padding: 25px;
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .stat-dash-card:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }

        .stat-dash-info h3 {
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }

        .stat-dash-value {
            font-size: 28px;
            font-weight: 800;
            color: var(--text-primary);
        }

        .stat-dash-icon {
            width: 50px;
            height: 50px;
            border-radius: 16px;
            background: var(--stat-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
        }

        .selection-3d-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 25px;
            margin: 25px 0;
        }

        .selection-3d-card {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 30px;
            cursor: pointer;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 2px solid transparent;
            position: relative;
            text-align: center;
        }

        .selection-3d-card:hover {
            transform: var(--3d-transform-hover) scale(1.02);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }

        .selection-3d-card.selected {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.1), var(--3d-shadow), var(--bevel-light);
        }

        .selection-3d-card.selected::after {
            content: '\\f00c';
            font-family: 'Font Awesome 6 Free';
            font-weight: 900;
            position: absolute;
            top: 15px;
            right: 15px;
            width: 28px;
            height: 28px;
            background: var(--accent-primary);
            color: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 12px;
            box-shadow: 0 4px 10px rgba(99, 102, 241, 0.4);
        }

        .selection-icon-3d {
            width: 60px;
            height: 60px;
            border-radius: 20px;
            background: var(--stat-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 20px;
            font-size: 26px;
            color: white;
            box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        }

        .selection-title-3d {
            font-size: 18px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 10px;
        }

        .selection-desc-3d {
            font-size: 14px;
            color: var(--text-secondary);
            line-height: 1.6;
            margin-bottom: 15px;
        }

        .selection-formula-3d {
            background: var(--bg-light);
            color: var(--accent-primary);
            padding: 12px 20px;
            border-radius: 12px;
            font-family: 'Cambria Math', serif;
            font-size: 15px;
            display: inline-block;
            font-weight: 600;
            box-shadow: var(--inner-shadow);
        }

        .input-3d {
            width: 100%;
            padding: 14px 18px;
            border: none;
            border-radius: var(--border-radius-sm);
            background: var(--bg-light);
            color: var(--text-primary);
            font-size: 15px;
            font-weight: 500;
            box-shadow: var(--inner-shadow), var(--bevel-light);
            transition: all 0.3s ease;
            outline: none;
        }

        .input-3d:focus {
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2), var(--inner-shadow);
        }

        .table-3d-wrapper {
            overflow-x: auto;
            margin: 25px 0;
            border-radius: var(--border-radius-lg);
            box-shadow: var(--3d-shadow);
            background: var(--bg-card);
            border: 1px solid var(--glass-border);
        }

        .data-table-3d {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
        }

        .data-table-3d th {
            background: linear-gradient(180deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            color: white;
            padding: 18px;
            text-align: center;
            font-weight: 700;
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .data-table-3d th:first-child {
            border-radius: var(--border-radius-lg) 0 0 0;
        }

        .data-table-3d th:last-child {
            border-radius: 0 var(--border-radius-lg) 0 0;
        }

        .data-table-3d td {
            padding: 16px;
            text-align: center;
            border-bottom: 1px solid var(--glass-border);
            background: var(--bg-card);
            color: var(--text-primary);
            font-weight: 500;
        }

        .data-table-3d tr:last-child td:first-child {
            border-radius: 0 0 0 var(--border-radius-lg);
        }

        .data-table-3d tr:last-child td:last-child {
            border-radius: 0 0 var(--border-radius-lg) 0;
        }

        .data-table-3d input {
            width: 100%;
            padding: 12px;
            border: none;
            border-radius: 12px;
            background: var(--bg-light);
            text-align: center;
            font-size: 14px;
            color: var(--text-primary);
            font-weight: 600;
            box-shadow: var(--inner-shadow);
            transition: all 0.3s ease;
        }

        .data-table-3d input:focus {
            box-shadow: 0 0 0 2px var(--accent-primary), var(--inner-shadow);
        }

        .matrix-3d-container {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 35px;
            margin: 25px 0;
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .matrix-3d-title {
            font-size: 20px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            gap: 12px;
            background: var(--bg-light);
            padding: 15px 35px;
            border-radius: 50px;
            box-shadow: var(--inner-shadow);
            text-align: center;
        }

        .matrix-3d-formula {
            background: var(--bg-light);
            color: var(--accent-primary);
            padding: 12px 25px;
            border-radius: 12px;
            font-family: 'Cambria Math', serif;
            font-size: 16px;
            font-weight: 600;
            box-shadow: var(--inner-shadow);
            margin-bottom: 25px;
            text-align: center;
        }

        .matrix-3d-wrapper {
            width: 100%;
            display: flex;
            justify-content: center;
            overflow-x: auto;
        }

        .matrix-3d {
            border-collapse: separate;
            border-spacing: 4px;
            margin: 0 auto;
        }

        .matrix-3d th {
            background: linear-gradient(180deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            color: white;
            padding: 14px 18px;
            font-weight: 700;
            font-size: 14px;
            border-radius: 12px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.2);
        }

        .matrix-3d td {
            padding: 12px 16px;
            text-align: center;
            background: var(--bg-light);
            border-radius: 10px;
            font-weight: 600;
            color: var(--text-primary);
            box-shadow: var(--inner-shadow);
            min-width: 70px;
        }

        .upload-3d-zone {
            background: var(--bg-card);
            border: 3px dashed var(--glass-border);
            border-radius: var(--border-radius-lg);
            padding: 50px;
            text-align: center;
            margin: 25px 0;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            cursor: pointer;
            box-shadow: var(--3d-shadow), var(--bevel-light);
        }

        .upload-3d-zone:hover {
            border-color: var(--accent-primary);
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light);
        }

        .upload-icon-3d {
            width: 90px;
            height: 90px;
            border-radius: 30px;
            background: var(--stat-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 25px;
            font-size: 36px;
            color: white;
            box-shadow: 0 15px 35px rgba(0,0,0,0.2);
        }

        .btn-3d {
            padding: 14px 28px;
            border-radius: var(--border-radius-sm);
            font-weight: 700;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: inline-flex;
            align-items: center;
            gap: 10px;
            border: none;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            box-shadow: var(--3d-shadow), var(--bevel-light);
        }

        .btn-3d-primary {
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            color: white;
        }

        .btn-3d-primary:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light);
        }

        .btn-3d-secondary {
            background: var(--bg-light);
            color: var(--text-secondary);
            box-shadow: var(--inner-shadow), var(--bevel-light);
        }

        .btn-3d-secondary:hover {
            color: var(--accent-primary);
            box-shadow: var(--3d-shadow), var(--bevel-light);
        }

        .btn-import {
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            border: none;
            padding: 14px 28px;
            border-radius: var(--border-radius-sm);
            font-weight: 700;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: inline-flex;
            align-items: center;
            gap: 10px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            box-shadow: var(--3d-shadow), var(--bevel-light);
            margin-left: 15px;
        }

        .btn-import:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light);
        }

        .alert-3d {
            padding: 18px 25px;
            border-radius: var(--border-radius-md);
            margin: 25px 0;
            display: none;
            font-weight: 600;
            text-align: center;
            box-shadow: var(--3d-shadow);
            border: 1px solid transparent;
        }

        .alert-3d-success {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(16, 185, 129, 0.05) 100%);
            border-color: rgba(16, 185, 129, 0.3);
            color: var(--accent-success);
        }

        .alert-3d-error {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(239, 68, 68, 0.05) 100%);
            border-color: rgba(239, 68, 68, 0.3);
            color: var(--accent-danger);
        }

        .graph-3d-container {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 25px;
            margin-bottom: 30px;
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            height: 480px;
        }

        .badge-3d {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 16px;
            border-radius: 50px;
            font-size: 12px;
            font-weight: 700;
            box-shadow: var(--3d-shadow);
            background: var(--bg-light);
            color: var(--accent-primary);
            border: 1px solid var(--glass-border);
        }

        .info-3d-box {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.05) 100%);
            border-left: 4px solid var(--accent-primary);
            padding: 25px;
            border-radius: 0 var(--border-radius-md) var(--border-radius-md) 0;
            margin: 25px 0;
            box-shadow: var(--3d-shadow);
        }

        .loading-3d {
            display: none;
            text-align: center;
            padding: 50px;
        }

        .spinner-3d {
            width: 60px;
            height: 60px;
            border: 4px solid var(--bg-light);
            border-top: 4px solid var(--accent-primary);
            border-radius: 50%;
            animation: spin3d 1s linear infinite;
            margin: 0 auto 20px;
            box-shadow: 0 0 20px rgba(99, 102, 241, 0.3);
        }

        @keyframes spin3d {
            to { transform: rotate(360deg); }
        }

        .hidden {
            display: none !important;
        }

        .sheet-modal-overlay {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0, 0, 0, 0.6);
            backdrop-filter: blur(8px);
            display: none;
            justify-content: center;
            align-items: center;
            z-index: 2000;
            animation: fadeIn 0.3s ease;
        }

        .sheet-modal-overlay.active {
            display: flex;
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        .sheet-modal {
            background: var(--bg-card);
            border-radius: var(--border-radius-lg);
            padding: 40px;
            max-width: 800px;
            width: 90%;
            max-height: 80vh;
            overflow-y: auto;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
            border: 1px solid var(--glass-border);
            animation: slideUp 0.4s ease;
        }

        @keyframes slideUp {
            from { 
                opacity: 0;
                transform: translateY(30px);
            }
            to { 
                opacity: 1;
                transform: translateY(0);
            }
        }

        .sheet-modal-header {
            text-align: center;
            margin-bottom: 30px;
        }

        .sheet-modal-title {
            font-size: 24px;
            font-weight: 800;
            color: var(--text-primary);
            margin-bottom: 10px;
        }

        .sheet-modal-subtitle {
            color: var(--text-secondary);
            font-size: 14px;
        }

        .sheets-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .sheet-card {
            background: var(--bg-light);
            border-radius: var(--border-radius-md);
            padding: 25px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            border: 2px solid transparent;
            text-align: center;
            box-shadow: var(--inner-shadow);
        }

        .sheet-card:hover {
            transform: translateY(-5px);
            box-shadow: var(--3d-shadow);
            border-color: var(--accent-primary);
        }

        .sheet-card.selected {
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            color: white;
            border-color: var(--accent-primary);
            box-shadow: 0 10px 30px rgba(99, 102, 241, 0.3);
        }

        .sheet-card.selected .sheet-icon,
        .sheet-card.selected .sheet-name,
        .sheet-card.selected .sheet-info {
            color: white;
        }

        .sheet-icon {
            font-size: 36px;
            color: var(--accent-primary);
            margin-bottom: 15px;
        }

        .sheet-name {
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 8px;
            word-break: break-word;
        }

        .sheet-info {
            font-size: 12px;
            color: var(--text-secondary);
        }

        .sheet-modal-footer {
            display: flex;
            justify-content: center;
            gap: 15px;
        }

        .afd-submenu {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
            padding: 20px;
            background: var(--bg-light);
            border-radius: var(--border-radius-lg);
            box-shadow: var(--inner-shadow);
        }

        .afd-submenu-btn {
            padding: 12px 20px;
            border-radius: var(--border-radius-sm);
            font-weight: 700;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            border: none;
            background: var(--bg-card);
            color: var(--text-primary);
            box-shadow: var(--3d-shadow), var(--bevel-light);
        }

        .afd-submenu-btn:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light);
            color: var(--accent-primary);
        }

        .afd-submenu-btn.active {
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            color: white;
        }

        .afd-section {
            display: none;
        }

        .afd-section.active {
            display: block;
            animation: fadeIn 0.3s ease;
        }

        @media (max-width: 1200px) {
            .stats-dashboard { grid-template-columns: repeat(2, 1fr); }
            .selection-3d-grid { grid-template-columns: 1fr; }
            .var-stats-grid { grid-template-columns: repeat(2, 1fr); }
        }

        @media (max-width: 768px) {
            .sidebar { transform: translateX(-100%); width: 280px !important; }
            .sidebar.collapsed { transform: translateX(-100%); }
            .main-content { margin-left: 0 !important; padding: 20px; }
            .top-controls { right: 20px; top: 10px; }
            .top-header { flex-direction: column; gap: 20px; text-align: center; }
            .page-title { font-size: 24px; }
            .stats-dashboard { grid-template-columns: 1fr; }
            .var-stats-grid { grid-template-columns: 1fr; }
            .sheets-grid { grid-template-columns: 1fr; }
        }

        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: transparent;
        }

        ::-webkit-scrollbar-thumb {
            background: var(--accent-primary);
            border-radius: 10px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: var(--accent-secondary);
        }
        
        .eigen-card {
            background: var(--bg-card);
            border-radius: var(--border-radius-md);
            padding: 20px;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 1px solid var(--glass-border);
            text-align: center;
        }
        
        .eigen-card:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }
        
        .eigen-vector-name {
            font-size: 20px;
            font-weight: 800;
            color: var(--accent-primary);
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--accent-primary);
            display: inline-block;
        }
        
        .eigen-vector-set {
            background: var(--bg-light);
            padding: 12px 16px;
            border-radius: 12px;
            font-family: 'Courier New', monospace;
            font-size: 14px;
            font-weight: 600;
            color: var(--accent-gold);
            margin: 15px 0;
            text-align: center;
            word-break: break-word;
            box-shadow: var(--inner-shadow);
        }
        
        .eigen-values-list {
            text-align: left;
            margin-top: 15px;
        }
        
        .eigen-value-item {
            display: flex;
            justify-content: space-between;
            padding: 8px 12px;
            margin: 5px 0;
            background: var(--bg-light);
            border-radius: 12px;
            font-size: 14px;
            font-weight: 500;
        }
        
        .eigen-value-item .var-name {
            color: var(--text-secondary);
        }
        
        .eigen-value-item .var-coef {
            color: var(--accent-primary);
            font-weight: 700;
            font-family: monospace;
        }
        
        .eigen-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
            gap: 25px;
            margin-top: 20px;
        }
        
        .btn-export {
            background: linear-gradient(135deg, var(--accent-success) 0%, #059669 100%);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: var(--border-radius-sm);
            font-weight: 700;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: inline-flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 5px 15px rgba(16, 185, 129, 0.3);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-left: 15px;
        }
        
        .btn-export:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(16, 185, 129, 0.4);
        }
        
        .btn-export-sm {
            padding: 8px 16px;
            font-size: 12px;
        }
        
        .class-card {
            background: var(--bg-card);
            border-radius: var(--border-radius-md);
            padding: 20px;
            cursor: pointer;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: var(--3d-shadow), var(--bevel-light), var(--bevel-dark);
            border: 2px solid transparent;
            text-align: center;
        }
        
        .class-card:hover {
            transform: var(--3d-transform-hover);
            box-shadow: var(--3d-shadow-hover), var(--bevel-light), var(--bevel-dark);
        }
        
        .class-card.selected {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.1), var(--3d-shadow), var(--bevel-light);
        }
        
        .afd-results-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 25px;
            margin-top: 20px;
        }
        
        .afd-result-card {
            background: var(--bg-light);
            border-radius: var(--border-radius-md);
            padding: 20px;
            box-shadow: var(--inner-shadow);
        }
        
        .afd-projection-plot {
            height: 450px;
            margin-top: 20px;
        }
        
        .diagonal-cell-highlight {
            background: var(--stat-gradient);
            color: white;
            font-weight: 800;
        }
        
        .upload-controls {
            display: flex;
            justify-content: center;
            align-items: center;
            margin-top: 10px;
            margin-bottom: 20px;
        }
    </style>
</head>
<body data-color="blue">
    <div class="top-controls">
        <button class="control-btn" onclick="toggleTheme()" title="Mode Sombre/Clair">
            <i class="fas fa-moon" id="themeIcon"></i>
        </button>
        <button class="control-btn" onclick="toggleColorPalette()" title="Changer les couleurs" style="position: relative;">
            <i class="fas fa-palette"></i>
            <div class="color-palette" id="colorPalette">
                <div class="color-item" onclick="setThemeColor('blue')">
                    <div class="color-dot" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);"></div>
                    <span>Violet Pro</span>
                </div>
                <div class="color-item" onclick="setThemeColor('green')">
                    <div class="color-dot" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);"></div>
                    <span>Vert Nature</span>
                </div>
                <div class="color-item" onclick="setThemeColor('orange')">
                    <div class="color-dot" style="background: linear-gradient(135deg, #f12711 0%, #f5af19 100%);"></div>
                    <span>Orange Energie</span>
                </div>
                <div class="color-item" onclick="setThemeColor('pink')">
                    <div class="color-dot" style="background: linear-gradient(135deg, #ec008c 0%, #fc6767 100%);"></div>
                    <span>Rose Dynamique</span>
                </div>
                <div class="color-item" onclick="setThemeColor('cyan')">
                    <div class="color-dot" style="background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);"></div>
                    <span>Cyan Techno</span>
                </div>
            </div>
        </button>
    </div>

    <div class="sheet-modal-overlay" id="sheetModal">
        <div class="sheet-modal">
            <div class="sheet-modal-header">
                <h2 class="sheet-modal-title"><i class="fas fa-layer-group" style="color: var(--accent-primary); margin-right: 10px;"></i>Sélectionner une Feuille</h2>
                <p class="sheet-modal-subtitle">Le fichier Excel contient plusieurs feuilles. Veuillez choisir celle à analyser.</p>
            </div>
            <div class="sheets-grid" id="sheetsContainer"></div>
            <div class="sheet-modal-footer">
                <button class="btn-3d btn-3d-secondary" onclick="closeSheetModal()">
                    <i class="fas fa-times"></i> Annuler
                </button>
                <button class="btn-3d btn-3d-primary" onclick="confirmSheetSelection()">
                    <i class="fas fa-check"></i> Confirmer
                </button>
            </div>
        </div>
    </div>

    <aside class="sidebar" id="sidebar">
        <button class="sidebar-toggle" onclick="toggleSidebar()">
            <i class="fas fa-chevron-left"></i>
        </button>
        
        <div class="sidebar-header">
            <div class="avatar"><i class="fas fa-user"></i></div>
            <div class="user-name">ANALYST</div>
            <div class="user-email">analyst@data.com</div>
        </div>

        <nav class="nav-menu">
            <div class="nav-section">
                <div class="nav-section-title">Navigation</div>
                <ul>
                    <li class="nav-item">
                        <a class="nav-link active" onclick="showSection('algorithmSelection')">
                            <i class="fas fa-sliders-h nav-icon"></i>
                            <span>Configuration</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('dataInput')">
                            <i class="fas fa-table nav-icon"></i>
                            <span>Données</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('dashboardCard')">
                            <i class="fas fa-tachometer-alt nav-icon"></i>
                            <span>Dashboard</span>
                        </a>
                    </li>
                </ul>
            </div>

            <div class="nav-section">
                <div class="nav-section-title">Analyse ACP</div>
                <ul>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('pcaCalculation')">
                            <i class="fas fa-calculator nav-icon"></i>
                            <span>Résultats ACP</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('matrices')">
                            <i class="fas fa-border-all nav-icon"></i>
                            <span>Matrices ACP</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('eigenAnalysis')">
                            <i class="fas fa-chart-line nav-icon"></i>
                            <span>Valeurs Propres ACP</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('components')">
                            <i class="fas fa-cube nav-icon"></i>
                            <span>Composantes ACP</span>
                        </a>
                    </li>
                    <li class="nav-item hidden" id="contribNavItem">
                        <a class="nav-link" onclick="showSection('contributions')">
                            <i class="fas fa-pie-chart nav-icon"></i>
                            <span>Contributions ACP</span>
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" onclick="showSection('visualizations')">
                            <i class="fas fa-chart-bar nav-icon"></i>
                            <span>Graphiques ACP</span>
                        </a>
                    </li>
                </ul>
            </div>

            <div class="nav-section">
                <div class="nav-section-title">Analyse AFD</div>
                <ul>
                    <li class="nav-item" id="afdNavItem">
                        <a class="nav-link" onclick="showSection('afdResults')">
                            <i class="fas fa-project-diagram nav-icon"></i>
                            <span>Résultats AFD</span>
                        </a>
                    </li>
                </ul>
            </div>
        </nav>
    </aside>

    <main class="main-content">
        <div class="top-header">
            <div>
                <h1 class="page-title">Analyse Factorielle</h1>
                <div class="page-subtitle">ACP & AFD - Dashboard Analytics Pro 3D</div>
            </div>
            <div style="display: flex; gap: 15px; align-items: center;">
                <button class="btn-export" id="exportAllBtn" onclick="exportAllMatrices()" style="display: none;">
                    <i class="fas fa-download"></i> Export All
                </button>
                <button class="btn-run" onclick="runAnalysis()">
                    <i class="fas fa-play"></i> Lancer l'Analyse
                </button>
            </div>
        </div>

        <div class="alert-3d alert-3d-success" id="successAlert"></div>
        <div class="alert-3d alert-3d-error" id="errorAlert"></div>

        <div id="algorithmSelection" class="card-3d">
            <div class="card-header">
                <div>
                    <h2 class="card-title"><i class="fas fa-sliders-h" style="color: var(--accent-primary);"></i> Configuration</h2>
                </div>
            </div>

            <div style="margin-bottom: 30px;">
                <h3 style="font-size: 16px; margin-bottom: 20px; color: var(--text-primary); text-align: center; font-weight: 700;">
                    Choisissez la méthode d'analyse
                </h3>
                <div class="selection-3d-grid">
                    <div class="selection-3d-card selected" id="methodACP" onclick="selectAnalysisMethod('acp')">
                        <div class="selection-icon-3d"><i class="fas fa-chart-line"></i></div>
                        <div class="selection-title-3d">Analyse en Composantes Principales (ACP)</div>
                        <div class="selection-desc-3d">Réduction de dimension pour variables continues</div>
                        <div class="selection-formula-3d">ACP: réduction de dimension</div>
                    </div>
                    <div class="selection-3d-card" id="methodAFD" onclick="selectAnalysisMethod('afd')">
                        <div class="selection-icon-3d"><i class="fas fa-project-diagram"></i></div>
                        <div class="selection-title-3d">Analyse Factorielle Discriminante (AFD)</div>
                        <div class="selection-desc-3d">Classification supervisée avec groupes prédéfinis</div>
                        <div class="selection-formula-3d">AFD: séparation des classes</div>
                    </div>
                </div>
            </div>

            <div id="acpConfig" style="display: block;">
                <div class="selection-3d-grid">
                    <div class="selection-3d-card selected" id="acpNormee" onclick="selectACPType('normee')">
                        <div class="selection-icon-3d"><i class="fas fa-balance-scale"></i></div>
                        <div class="selection-title-3d">ACP Normée</div>
                        <div class="selection-desc-3d">Standardisation complète avec matrice de corrélation</div>
                        <div class="selection-formula-3d">Z = (X - μ) / σ</div>
                    </div>
                    <div class="selection-3d-card" id="acpNonNormee" onclick="selectACPType('non-normee')">
                        <div class="selection-icon-3d"><i class="fas fa-compress-arrows-alt"></i></div>
                        <div class="selection-title-3d">ACP Non Normée</div>
                        <div class="selection-desc-3d">Centrage uniquement avec variance-covariance</div>
                        <div class="selection-formula-3d">Xc = X - μ</div>
                    </div>
                </div>

                <div id="dataTypeSelector" class="hidden" style="margin-top: 30px;">
                    <h3 style="font-size: 16px; margin-bottom: 20px; color: var(--text-primary); text-align: center; font-weight: 700;">
                        Type de Données
                    </h3>
                    <div class="selection-3d-grid">
                        <div class="selection-3d-card selected" id="dataHomogeneous" onclick="selectDataType('homogeneous')">
                            <div class="selection-icon-3d"><i class="fas fa-check-circle"></i></div>
                            <div class="selection-title-3d">Homogènes</div>
                            <div class="selection-desc-3d">Mêmes unités et échelles</div>
                            <div class="selection-formula-3d">V = (1/n) XcᵀXc</div>
                        </div>
                        <div class="selection-3d-card" id="dataHeterogeneous" onclick="selectDataType('heterogeneous')">
                            <div class="selection-icon-3d"><i class="fas fa-exclamation-triangle"></i></div>
                            <div class="selection-title-3d">Hétérogènes</div>
                            <div class="selection-desc-3d">Unités et échelles différentes</div>
                            <div class="selection-formula-3d">M = diag(1/σ²)</div>
                        </div>
                    </div>
                </div>

                <div style="margin-top: 30px;">
                    <h3 style="font-size: 16px; margin-bottom: 20px; color: var(--text-primary); text-align: center; font-weight: 700;">
                        Critère de Sélection
                    </h3>
                    <div class="selection-3d-grid" id="criteriaOptions">
                        <div class="selection-3d-card selected" id="criteriaKaiser" onclick="selectCriteria('kaiser')">
                            <div class="selection-icon-3d"><i class="fas fa-greater-than"></i></div>
                            <div class="selection-title-3d">Critère de Kaiser</div>
                            <div class="selection-desc-3d">Valeurs propres supérieures à 1</div>
                            <div class="selection-formula-3d">λ > 1</div>
                        </div>
                        <div class="selection-3d-card" id="criteriaQualite" onclick="selectCriteria('qualite')">
                            <div class="selection-icon-3d"><i class="fas fa-percentage"></i></div>
                            <div class="selection-title-3d">Qualité 80%</div>
                            <div class="selection-desc-3d">Cumul jusqu'à 80% de variance</div>
                            <div class="selection-formula-3d">Σλ/Trace ≥ 0.8</div>
                        </div>
                    </div>
                </div>

                <div class="info-3d-box">
                    <h4 style="margin-bottom: 15px; color: var(--accent-primary); font-weight: 700;">
                        <i class="fas fa-lightbulb" style="margin-right: 10px;"></i>Guide de Sélection
                    </h4>
                    <ul style="color: var(--text-secondary); padding-left: 20px; line-height: 2; font-size: 14px;">
                        <li><strong>ACP Normée:</strong> Variables avec unités différentes ou échelles variées</li>
                        <li><strong>ACP Non Normée:</strong> Variables homogènes (même unité, même ordre)</li>
                        <li><strong>Contributions:</strong> Uniquement disponibles pour ACP Non Normée</li>
                    </ul>
                </div>
            </div>

            <div id="afdConfig" style="display: none;">
                <div class="info-3d-box">
                    <h4 style="margin-bottom: 15px; color: var(--accent-primary); font-weight: 700;">
                        <i class="fas fa-info-circle" style="margin-right: 10px;"></i>Analyse Factorielle Discriminante (AFD)
                    </h4>
                    <ul style="color: var(--text-secondary); padding-left: 20px; line-height: 2; font-size: 14px;">
                        <li><strong>Objectif:</strong> Trouver les axes qui maximisent la séparation entre les groupes</li>
                        <li><strong>Principe:</strong> Maximiser la variance inter-classe / variance intra-classe</li>
                        <li><strong>Format du fichier:</strong>
                            <ul style="margin-top: 8px; margin-left: 20px;">
                                <li><strong style="color: var(--accent-gold);">Colonne 1:</strong> La CLASSE (groupe) - obligatoire</li>
                                <li><strong style="color: var(--accent-gold);">Colonne 2:</strong> Le NOM/LABEL de l'individu</li>
                                <li><strong style="color: var(--accent-gold);">Colonnes suivantes:</strong> Les VARIABLES numériques</li>
                            </ul>
                        </li>
                        <li><strong>Sorties:</strong> Axes discriminants, projection des données, classification</li>
                    </ul>
                </div>
            </div>

            <div style="text-align: center; margin-top: 30px;">
                <button class="btn-3d btn-3d-primary" onclick="confirmChoice()">
                    <i class="fas fa-arrow-right"></i> Continuer
                </button>
            </div>
        </div>

        <div id="dataInput" class="card-3d hidden">
            <div class="card-header">
                <div>
                    <h2 class="card-title"><i class="fas fa-table" style="color: var(--accent-primary);"></i> Données</h2>
                </div>
                <div>
                    <span class="badge-3d" id="methodBadge">ACP</span>
                    <span class="badge-3d" id="acpTypeBadge">ACP Normée</span>
                    <span class="badge-3d hidden" id="dataTypeBadge">Homogène</span>
                </div>
            </div>

            <div class="upload-3d-zone" onclick="document.getElementById('fileUpload').click()">
                <div class="upload-icon-3d"><i class="fas fa-cloud-upload-alt"></i></div>
                <h3 style="margin-bottom: 10px; color: var(--text-primary); font-weight: 700;">Importer un Fichier</h3>
                <p style="color: var(--text-secondary); margin-bottom: 20px;">Excel ou CSV</p>
                <input type="file" id="fileUpload" class="hidden" accept=".xlsx,.xls,.csv" onchange="handleFileSelect(this)">
                <button class="btn-3d btn-3d-secondary" onclick="event.stopPropagation(); document.getElementById('fileUpload').click()">
                    <i class="fas fa-folder-open"></i> Parcourir
                </button>
                <p id="fileNameDisplay" style="margin-top: 15px; color: var(--text-secondary); font-size: 14px;">
                    Aucun fichier sélectionné
                </p>
            </div>

            <div class="upload-controls">
                <button class="btn-import" id="importBtn" onclick="importSelectedSheet()" style="display: none;">
                    <i class="fas fa-file-import"></i> Importer
                </button>
            </div>

            <div style="display: flex; justify-content: space-between; align-items: center; margin: 25px 0; flex-wrap: wrap; gap: 15px;">
                <div style="color: var(--text-secondary); font-size: 14px; font-weight: 600;">
                    <span id="tableDimensions">6 × 3</span> | 
                    <span id="variablesCount">3 variables</span> | 
                    <span id="observationsCount">6 observations</span>
                </div>
                <div style="display: flex; gap: 10px;">
                    <button class="btn-3d btn-3d-secondary" onclick="addRow()"><i class="fas fa-plus"></i> Ligne</button>
                    <button class="btn-3d btn-3d-secondary" onclick="removeRow()"><i class="fas fa-minus"></i> Ligne</button>
                    <button class="btn-3d btn-3d-secondary" onclick="addColumn()"><i class="fas fa-columns"></i> Col</button>
                    <button class="btn-3d btn-3d-secondary" onclick="resetData()"><i class="fas fa-redo"></i> Reset</button>
                </div>
            </div>

            <div class="table-3d-wrapper">
                <table class="data-table-3d" id="dataTable">
                    <thead><tr id="tableHeader"><tr></thead>
                    <tbody id="tableBody"></tbody>
                </table>
            </div>

            <div style="text-align: center; margin-top: 30px;">
                <button class="btn-3d btn-3d-primary" onclick="runAnalysis()">
                    <i class="fas fa-calculator"></i> Lancer l'Analyse
                </button>
            </div>
        </div>

        <div id="dashboardCard" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-tachometer-alt" style="color: var(--accent-primary);"></i> Dashboard</h2>
            </div>

            <div class="stats-dashboard">
                <div class="stat-dash-card" onclick="showSection('pcaCalculation')" id="dashboardResults">
                    <div class="stat-dash-info">
                        <h3>Résultats</h3>
                        <div class="stat-dash-value">ACP</div>
                    </div>
                    <div class="stat-dash-icon"><i class="fas fa-calculator"></i></div>
                </div>
                <div class="stat-dash-card" onclick="showSection('matrices')" id="dashboardMatrices">
                    <div class="stat-dash-info">
                        <h3>Matrices ACP</h3>
                        <div class="stat-dash-value" id="matrixCount">3</div>
                    </div>
                    <div class="stat-dash-icon"><i class="fas fa-border-all"></i></div>
                </div>
                <div class="stat-dash-card" onclick="showSection('eigenAnalysis')" id="dashboardEigen">
                    <div class="stat-dash-info">
                        <h3>Valeurs Propres ACP</h3>
                        <div class="stat-dash-value" id="eigenCount">3</div>
                    </div>
                    <div class="stat-dash-icon"><i class="fas fa-wave-square"></i></div>
                </div>
                <div class="stat-dash-card" onclick="showSection('visualizations')" id="dashboardViz">
                    <div class="stat-dash-info">
                        <h3>Graphiques</h3>
                        <div class="stat-dash-value">4</div>
                    </div>
                    <div class="stat-dash-icon"><i class="fas fa-chart-bar"></i></div>
                </div>
            </div>

            <div class="stat-dash-card hidden" id="contributionDashboardCard" onclick="showSection('contributions')" style="max-width: 300px;">
                <div class="stat-dash-info">
                    <h3>Contributions ACP</h3>
                    <div class="stat-dash-value">CTR</div>
                </div>
                <div class="stat-dash-icon"><i class="fas fa-pie-chart"></i></div>
            </div>

            <div style="text-align: center; margin-top: 30px;">
                <button class="btn-3d btn-3d-secondary" onclick="newAnalysis()">
                    <i class="fas fa-redo"></i> Nouvelle Analyse
                </button>
            </div>
        </div>

        <div id="pcaCalculation" class="card-3d hidden">
            <div class="card-header">
                <div>
                    <h2 class="card-title"><i class="fas fa-calculator" style="color: var(--accent-primary);"></i> Résultats ACP</h2>
                </div>
                <span class="badge-3d" id="acpTypeBadgeCalc">ACP Normée</span>
            </div>

            <div class="loading-3d" id="loading">
                <div class="spinner-3d"></div>
                <p style="color: var(--accent-primary); font-weight: 600;">Calcul en cours...</p>
            </div>

            <div id="varsSection" class="hidden">
                <h3 style="margin-bottom: 20px; color: var(--text-primary); font-size: 16px; font-weight: 700;">
                    <i class="fas fa-chart-bar" style="margin-right: 10px; color: var(--accent-primary);"></i>Cliquez sur une variable pour voir ses statistiques
                </h3>
                <div class="vars-grid" id="varsContainer"></div>
                
                <div class="var-details-panel" id="varDetailsPanel">
                    <div class="var-details-header">
                        <div class="var-details-title" id="varDetailsTitle">Variable X1</div>
                        <button class="var-details-close" onclick="closeVarDetails()">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    <div class="var-stats-grid" id="varStatsGrid"></div>
                </div>
            </div>

            <div id="resultsContent" style="margin-top: 30px;"></div>
        </div>

        <div id="matrices" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-border-all" style="color: var(--accent-primary);"></i> Matrices ACP</h2>
                <button class="btn-export btn-export-sm" onclick="exportMatrices()">
                    <i class="fas fa-file-excel"></i> Exporter
                </button>
            </div>
            <div id="matricesContent"></div>
        </div>

        <div id="eigenAnalysis" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-chart-line" style="color: var(--accent-primary);"></i> Valeurs Propres ACP</h2>
                <button class="btn-export btn-export-sm" onclick="exportEigen()">
                    <i class="fas fa-file-excel"></i> Exporter
                </button>
            </div>
            <div id="eigenContent"></div>
        </div>

        <div id="components" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-cube" style="color: var(--accent-primary);"></i> Composantes ACP</h2>
                <button class="btn-export btn-export-sm" onclick="exportComponents()">
                    <i class="fas fa-file-excel"></i> Exporter
                </button>
            </div>
            <div id="componentsContent"></div>
        </div>

        <div id="contributions" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-pie-chart" style="color: var(--accent-primary);"></i> Contributions ACP</h2>
                <button class="btn-export btn-export-sm" onclick="exportContributions()">
                    <i class="fas fa-file-excel"></i> Exporter
                </button>
            </div>
            
            <div id="contribNormeeMessage" class="alert-3d alert-3d-error" style="display: none;">
                <i class="fas fa-exclamation-triangle"></i> Contributions uniquement pour ACP Non Normée
            </div>
            
            <div id="contribContent">
                <div class="selection-3d-grid" style="max-width: 800px; margin: 0 auto;">
                    <div class="selection-3d-card selected" onclick="selectContributionMethod('relative')" id="contribRelative">
                        <div class="selection-icon-3d"><i class="fas fa-percent"></i></div>
                        <div class="selection-title-3d">Contribution Relative</div>
                        <div class="selection-formula-3d">CTR = (1/n) × C² / λ</div>
                    </div>
                    <div class="selection-3d-card" onclick="selectContributionMethod('cos2')" id="contribCos2">
                        <div class="selection-icon-3d"><i class="fas fa-circle"></i></div>
                        <div class="selection-title-3d">COS²</div>
                        <div class="selection-formula-3d">COS² = C² / d²(i)</div>
                    </div>
                </div>

                <div id="contribTableContainer" class="hidden" style="margin-top: 30px;">
                    <h3 style="text-align: center; margin-bottom: 20px; color: var(--text-primary); font-weight: 700;" id="contribTableTitle">
                        Contributions Relatives
                    </h3>
                    <div class="table-3d-wrapper">
                        <table class="data-table-3d" id="contribTable">
                            <thead id="contribTableHead"></thead>
                            <tbody id="contribTableBody"></tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        <div id="visualizations" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-chart-bar" style="color: var(--accent-primary);"></i> Visualisations ACP</h2>
            </div>
            <div class="graph-3d-container"><div id="screePlot"></div></div>
            <div class="graph-3d-container"><div id="correlationCircle"></div></div>
            <div class="graph-3d-container"><div id="scatterPlot"></div></div>
            <div class="graph-3d-container"><div id="variancePlot"></div></div>
        </div>

        <div id="afdResults" class="card-3d hidden">
            <div class="card-header">
                <h2 class="card-title"><i class="fas fa-project-diagram" style="color: var(--accent-primary);"></i> Analyse Factorielle Discriminante (AFD)</h2>
                <button class="btn-export btn-export-sm" onclick="exportAFDResults()">
                    <i class="fas fa-file-excel"></i> Exporter
                </button>
            </div>
            
            <div class="afd-submenu">
                <button class="afd-submenu-btn active" onclick="showAFDSection('matrices_afd')">
                    <i class="fas fa-border-all"></i> Matrices
                </button>
                <button class="afd-submenu-btn" onclick="showAFDSection('eigen_afd')">
                    <i class="fas fa-wave-square"></i> Valeurs Propres
                </button>
                <button class="afd-submenu-btn" onclick="showAFDSection('axes_afd')">
                    <i class="fas fa-vector-square"></i> Axes Discriminants
                </button>
                <button class="afd-submenu-btn" onclick="showAFDSection('centroids_afd')">
                    <i class="fas fa-chart-line"></i> Centroïdes
                </button>
                <button class="afd-submenu-btn" onclick="showAFDSection('projection_afd')">
                    <i class="fas fa-table"></i> Projection
                </button>
                <button class="afd-submenu-btn" onclick="showAFDSection('graph_afd')">
                    <i class="fas fa-chart-bar"></i> Graphique
                </button>
            </div>

            <div id="afdContent">
                <div class="loading-3d" id="afdLoading">
                    <div class="spinner-3d"></div>
                    <p style="color: var(--accent-primary); font-weight: 600;">Calcul AFD en cours...</p>
                </div>
                
                <div id="matrices_afd" class="afd-section active"></div>
                <div id="eigen_afd" class="afd-section"></div>
                <div id="axes_afd" class="afd-section"></div>
                <div id="centroids_afd" class="afd-section"></div>
                <div id="projection_afd" class="afd-section"></div>
                <div id="graph_afd" class="afd-section"></div>
            </div>
        </div>
    </main>

    <script>
        // Données par défaut - Structure: [valeurs des variables]
        let defaultData = [[9, 12, 10], [15, 9, 10], [5, 10, 8], [11, 13, 14], [11, 13, 8], [3, 15, 10]];
        let variables = ['X1', 'X2', 'X3'];
        let observationNames = ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5', 'Ind6'];
        let classLabels = ['A', 'A', 'A', 'B', 'B', 'B'];
        
        let pcaResult = null;
        let afdResult = null;
        let analysisMethod = 'acp';
        let acpType = 'normee';
        let dataType = 'homogeneous';
        let selectionCriteria = 'kaiser';
        let contributionMethod = 'relative';
        let isDarkMode = false;
        let isSidebarCollapsed = false;
        let currentVarIndex = -1;
        let currentFile = null;
        let availableSheets = [];
        let selectedSheet = null;

        document.addEventListener('DOMContentLoaded', function() {
            init();
            loadPreferences();
        });

        function init() {
            initTable();
            updateNavigation();
        }

        function toggleSidebar() {
            const sidebar = document.getElementById('sidebar');
            isSidebarCollapsed = !isSidebarCollapsed;
            sidebar.classList.toggle('collapsed', isSidebarCollapsed);
            localStorage.setItem('sidebarCollapsed', isSidebarCollapsed);
        }

        function toggleTheme() {
            isDarkMode = !isDarkMode;
            document.documentElement.setAttribute('data-theme', isDarkMode ? 'dark' : 'light');
            localStorage.setItem('theme', isDarkMode ? 'dark' : 'light');
            
            const icon = document.getElementById('themeIcon');
            if (isDarkMode) {
                icon.classList.remove('fa-moon');
                icon.classList.add('fa-sun');
            } else {
                icon.classList.remove('fa-sun');
                icon.classList.add('fa-moon');
            }
            
            if (pcaResult) updateCharts(pcaResult);
        }

        function toggleColorPalette() {
            document.getElementById('colorPalette').classList.toggle('active');
        }

        function setThemeColor(color) {
            document.body.setAttribute('data-color', color);
            localStorage.setItem('themeColor', color);
            document.getElementById('colorPalette').classList.remove('active');
            if (pcaResult) updateCharts(pcaResult);
            if (afdResult) createAFDProjectionPlot(afdResult);
        }

        function loadPreferences() {
            const savedTheme = localStorage.getItem('theme');
            if (savedTheme === 'dark') {
                isDarkMode = true;
                document.documentElement.setAttribute('data-theme', 'dark');
                document.getElementById('themeIcon').classList.remove('fa-moon');
                document.getElementById('themeIcon').classList.add('fa-sun');
            }
            
            const savedColor = localStorage.getItem('themeColor');
            if (savedColor) {
                document.body.setAttribute('data-color', savedColor);
            }
            
            const savedSidebar = localStorage.getItem('sidebarCollapsed');
            if (savedSidebar === 'true') {
                isSidebarCollapsed = true;
                document.getElementById('sidebar').classList.add('collapsed');
            }
        }

        function updateNavigation() {
            const links = document.querySelectorAll('.nav-link');
            links.forEach(link => link.classList.remove('active'));
            
            const visibleSection = ['algorithmSelection', 'dataInput', 'dashboardCard', 'pcaCalculation', 'matrices', 'eigenAnalysis', 'components', 'contributions', 'visualizations', 'afdResults']
                .find(id => !document.getElementById(id).classList.contains('hidden'));
            
            if (visibleSection) {
                const activeLink = document.querySelector(`a[onclick="showSection('${visibleSection}')"]`);
                if (activeLink) activeLink.classList.add('active');
            }
        }

        function showSection(sectionId) {
            const sections = ['algorithmSelection', 'dataInput', 'dashboardCard', 'pcaCalculation', 'matrices', 'eigenAnalysis', 'components', 'contributions', 'visualizations', 'afdResults'];
            sections.forEach(id => {
                const el = document.getElementById(id);
                if (el) el.classList.add('hidden');
            });
            
            const target = document.getElementById(sectionId);
            if (target) {
                target.classList.remove('hidden');
                updateNavigation();
                
                if (sectionId === 'matrices' && pcaResult) loadMatricesContent();
                if (sectionId === 'eigenAnalysis' && pcaResult) loadEigenContent();
                if (sectionId === 'components' && pcaResult) loadComponentsContent();
                if (sectionId === 'contributions' && pcaResult) loadContributionsContent();
                if (sectionId === 'visualizations' && pcaResult) updateCharts(pcaResult);
            }
        }

        function showAFDSection(sectionId) {
            const sections = ['matrices_afd', 'eigen_afd', 'axes_afd', 'centroids_afd', 'projection_afd', 'graph_afd'];
            sections.forEach(id => {
                const el = document.getElementById(id);
                if (el) el.classList.remove('active');
            });
            
            const btns = document.querySelectorAll('.afd-submenu-btn');
            btns.forEach(btn => btn.classList.remove('active'));
            
            const target = document.getElementById(sectionId);
            if (target) {
                target.classList.add('active');
                const btnMap = {
                    'matrices_afd': 0,
                    'eigen_afd': 1,
                    'axes_afd': 2,
                    'centroids_afd': 3,
                    'projection_afd': 4,
                    'graph_afd': 5
                };
                if (btnMap[sectionId] !== undefined) {
                    btns[btnMap[sectionId]].classList.add('active');
                }
            }
            
            if (afdResult && sectionId === 'graph_afd') {
                createAFDProjectionPlot(afdResult);
            }
        }

        function selectAnalysisMethod(method) {
            analysisMethod = method;
            document.querySelectorAll('#algorithmSelection .selection-3d-card').forEach(card => card.classList.remove('selected'));
            document.getElementById(method === 'acp' ? 'methodACP' : 'methodAFD').classList.add('selected');
            
            if (method === 'acp') {
                document.getElementById('acpConfig').style.display = 'block';
                document.getElementById('afdConfig').style.display = 'none';
                document.getElementById('methodBadge').innerHTML = 'ACP';
                document.getElementById('dashboardResults').innerHTML = '<h3>Résultats</h3><div class="stat-dash-value">ACP</div>';
                document.getElementById('exportAllBtn').style.display = 'none';
            } else {
                document.getElementById('acpConfig').style.display = 'none';
                document.getElementById('afdConfig').style.display = 'block';
                document.getElementById('methodBadge').innerHTML = 'AFD';
                document.getElementById('dashboardResults').innerHTML = '<h3>Résultats</h3><div class="stat-dash-value">AFD</div>';
            }
            initTable();
        }

        function selectACPType(type) {
            acpType = type;
            document.querySelectorAll('#acpConfig .selection-3d-card').forEach(card => card.classList.remove('selected'));
            
            if (type === 'normee') {
                document.getElementById('acpNormee').classList.add('selected');
                document.getElementById('dataTypeSelector').classList.add('hidden');
                document.getElementById('contributionDashboardCard').classList.add('hidden');
                document.getElementById('contribNavItem').classList.add('hidden');
                document.getElementById('acpTypeBadge').innerHTML = 'ACP Normée';
                document.getElementById('acpTypeBadgeCalc').innerHTML = 'ACP Normée';
            } else {
                document.getElementById('acpNonNormee').classList.add('selected');
                document.getElementById('dataTypeSelector').classList.remove('hidden');
                document.getElementById('contributionDashboardCard').classList.remove('hidden');
                document.getElementById('contribNavItem').classList.remove('hidden');
                document.getElementById('acpTypeBadge').innerHTML = 'ACP Non Normée';
                document.getElementById('acpTypeBadgeCalc').innerHTML = 'ACP Non Normée';
            }
        }

        function selectDataType(type) {
            dataType = type;
            document.querySelectorAll('#dataTypeSelector .selection-3d-card').forEach(card => card.classList.remove('selected'));
            document.getElementById(type === 'homogeneous' ? 'dataHomogeneous' : 'dataHeterogeneous').classList.add('selected');
            document.getElementById('dataTypeBadge').innerHTML = type === 'homogeneous' ? 'Homogène' : 'Hétérogène';
        }

        function selectCriteria(criteria) {
            selectionCriteria = criteria;
            document.querySelectorAll('#criteriaOptions .selection-3d-card').forEach(card => card.classList.remove('selected'));
            document.getElementById(criteria === 'kaiser' ? 'criteriaKaiser' : 'criteriaQualite').classList.add('selected');
        }

        function selectContributionMethod(method) {
            contributionMethod = method;
            document.querySelectorAll('#contribContent .selection-3d-card').forEach(opt => opt.classList.remove('selected'));
            document.getElementById(method === 'relative' ? 'contribRelative' : 'contribCos2').classList.add('selected');
            if (pcaResult && acpType === 'non-normee') loadContributionsContent();
        }

        function confirmChoice() {
            showSection('dataInput');
            updateBadges();
        }

        function updateBadges() {
            document.getElementById('methodBadge').innerHTML = analysisMethod === 'acp' ? 'ACP' : 'AFD';
            if (analysisMethod === 'acp') {
                document.getElementById('acpTypeBadge').classList.remove('hidden');
                if (acpType === 'non-normee') {
                    document.getElementById('dataTypeBadge').classList.remove('hidden');
                } else {
                    document.getElementById('dataTypeBadge').classList.add('hidden');
                }
            } else {
                document.getElementById('acpTypeBadge').classList.add('hidden');
                document.getElementById('dataTypeBadge').classList.add('hidden');
            }
        }

        function initTable() {
            const header = document.getElementById('tableHeader');
            const tbody = document.getElementById('tableBody');
            
            let headerHtml = '<th>Nom (Label)</th>';
            
            if (analysisMethod === 'afd') {
                headerHtml += '<th style="background: var(--accent-gold); color: #1e293b;">Classe (Groupe)</th>';
                for (let i = 0; i < variables.length; i++) {
                    headerHtml += `<th><input type="text" value="${variables[i]}" class="input-3d" style="font-weight: 700;" id="var${i}" onchange="variables[${i}] = this.value"></th>`;
                }
            } else {
                for (let i = 0; i < variables.length; i++) {
                    headerHtml += `<th><input type="text" value="${variables[i]}" class="input-3d" style="font-weight: 700;" id="var${i}" onchange="variables[${i}] = this.value"></th>`;
                }
            }
            header.innerHTML = headerHtml;
            
            tbody.innerHTML = '';
            for (let i = 0; i < defaultData.length; i++) {
                let rowHtml = `<tr>`;
                rowHtml += `<td><input type="text" value="${observationNames[i]}" class="input-3d" style="font-weight: 700; color: var(--accent-primary);" id="obsName${i}" onchange="observationNames[${i}] = this.value"></td>`;
                
                if (analysisMethod === 'afd') {
                    rowHtml += `<td><input type="text" value="${classLabels[i] || ''}" class="input-3d" style="background: var(--stat-gradient); color: white; font-weight: bold;" id="class_${i}" onchange="classLabels[${i}] = this.value"></td>`;
                    for (let j = 0; j < defaultData[i].length; j++) {
                        rowHtml += `<td><input type="number" value="${defaultData[i][j]}" class="input-3d" id="cell_${i}_${j}" onchange="defaultData[${i}][${j}] = parseFloat(this.value) || 0" step="0.1"></td>`;
                    }
                } else {
                    for (let j = 0; j < defaultData[i].length; j++) {
                        rowHtml += `<td><input type="number" value="${defaultData[i][j]}" class="input-3d" id="cell_${i}_${j}" onchange="defaultData[${i}][${j}] = parseFloat(this.value) || 0" step="0.1"></td>`;
                    }
                }
                rowHtml += `</tr>`;
                tbody.innerHTML += rowHtml;
            }
            
            updateTableInfo();
        }

        function updateTableInfo() {
            document.getElementById('tableDimensions').textContent = `${defaultData.length} × ${variables.length}`;
            document.getElementById('variablesCount').textContent = `${variables.length} variables`;
            document.getElementById('observationsCount').textContent = `${defaultData.length} observations`;
        }

        function addRow() {
            defaultData.push(new Array(variables.length).fill(0));
            observationNames.push(`Ind${defaultData.length}`);
            classLabels.push('');
            initTable();
            showAlert('success', 'Ligne ajoutée');
        }

        function removeRow() {
            if (defaultData.length > 2) {
                defaultData.pop();
                observationNames.pop();
                classLabels.pop();
                initTable();
                showAlert('success', 'Ligne supprimée');
            } else {
                showAlert('error', 'Minimum 2 lignes requises');
            }
        }

        function addColumn() {
            const newVar = prompt('Nom de la nouvelle variable:', `X${variables.length + 1}`);
            if (newVar) {
                variables.push(newVar);
                defaultData = defaultData.map(row => [...row, 0]);
                initTable();
                showAlert('success', 'Colonne ajoutée');
            }
        }

        function resetData() {
            if (confirm('Réinitialiser toutes les données ?')) {
                defaultData = [[9, 12, 10], [15, 9, 10], [5, 10, 8], [11, 13, 14], [11, 13, 8], [3, 15, 10]];
                variables = ['X1', 'X2', 'X3'];
                observationNames = ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5', 'Ind6'];
                classLabels = ['A', 'A', 'A', 'B', 'B', 'B'];
                initTable();
                showAlert('success', 'Données réinitialisées');
            }
        }

        function openSheetModal(sheets) {
            availableSheets = sheets;
            selectedSheet = null;
            
            const container = document.getElementById('sheetsContainer');
            container.innerHTML = '';
            
            sheets.forEach((sheet, index) => {
                const card = document.createElement('div');
                card.className = 'sheet-card';
                card.onclick = () => selectSheet(index);
                card.innerHTML = `
                    <div class="sheet-icon"><i class="fas fa-file-excel"></i></div>
                    <div class="sheet-name">${sheet.name}</div>
                    <div class="sheet-info">${sheet.rows} lignes × ${sheet.cols} colonnes</div>
                `;
                container.appendChild(card);
            });
            
            document.getElementById('sheetModal').classList.add('active');
        }

        function selectSheet(index) {
            selectedSheet = index;
            const cards = document.querySelectorAll('.sheet-card');
            cards.forEach((card, i) => {
                card.classList.toggle('selected', i === index);
            });
        }

        function closeSheetModal() {
            document.getElementById('sheetModal').classList.remove('active');
            document.getElementById('importBtn').style.display = 'none';
        }

        function confirmSheetSelection() {
            if (selectedSheet === null) {
                showAlert('error', 'Veuillez sélectionner une feuille');
                return;
            }
            
            document.getElementById('sheetModal').classList.remove('active');
            document.getElementById('importBtn').style.display = 'inline-flex';
            showAlert('success', 'Feuille sélectionnée. Cliquez sur "Importer" pour charger les données.');
        }

        async function importSelectedSheet() {
            if (!currentFile || selectedSheet === null) return;
            
            const formData = new FormData();
            formData.append('file', currentFile);
            formData.append('sheet_index', selectedSheet);
            formData.append('analysis_method', analysisMethod);
            
            try {
                const response = await fetch('/upload_excel_sheet', { method: 'POST', body: formData });
                const result = await response.json();
                
                if (result.success) {
                    if (analysisMethod === 'afd') {
                        defaultData = result.data;
                        variables = result.variables;
                        observationNames = result.observation_names;
                        classLabels = result.class_labels;
                    } else {
                        defaultData = result.data;
                        variables = result.variables;
                        observationNames = result.observation_names;
                    }
                    initTable();
                    showAlert('success', `Feuille "${result.sheet_name}" importée avec succès`);
                    document.getElementById('importBtn').style.display = 'none';
                } else {
                    throw new Error(result.error);
                }
            } catch (error) {
                showAlert('error', error.message);
            }
        }

        function handleFileSelect(input) {
            const file = input.files[0];
            if (file) {
                currentFile = file;
                document.getElementById('fileNameDisplay').textContent = file.name;
                checkAndUploadFile(file);
            }
        }

        async function checkAndUploadFile(file) {
            const formData = new FormData();
            formData.append('file', file);
            
            try {
                const response = await fetch('/check_excel_sheets', { method: 'POST', body: formData });
                const result = await response.json();
                
                if (result.success) {
                    if (result.has_multiple_sheets) {
                        openSheetModal(result.sheets);
                    } else {
                        selectedSheet = 0;
                        document.getElementById('importBtn').style.display = 'inline-flex';
                        showAlert('success', 'Fichier chargé. Cliquez sur "Importer" pour charger les données.');
                    }
                } else {
                    throw new Error(result.error);
                }
            } catch (error) {
                showAlert('error', error.message);
            }
        }

        function formatNumber(value) {
            if (value === null || value === undefined || isNaN(value)) return 'N/A';
            if (Math.abs(value - Math.round(value)) < 1e-10) return Math.round(value).toString();
            let str = value.toFixed(4);
            str = str.replace(/\\.?0+$/, '');
            return str;
        }

        function showAlert(type, message) {
            const alert = document.getElementById(type === 'success' ? 'successAlert' : 'errorAlert');
            alert.innerHTML = `<i class="fas fa-${type === 'success' ? 'check' : 'exclamation'}-circle" style="margin-right: 10px;"></i> ${message}`;
            alert.style.display = 'block';
            setTimeout(() => alert.style.display = 'none', type === 'success' ? 3000 : 5000);
        }

        async function runAnalysis() {
            if (analysisMethod === 'acp') {
                await calculatePCA();
            } else {
                await calculateAFD();
            }
        }

        // ========== FONCTIONS AFD ==========
        
        async function calculateAFD() {
            if (defaultData.length < 2 || variables.length < 1) {
                showAlert('error', 'Minimum 2 observations et 1 variable requises');
                return;
            }
            
            let X = [];
            let y = [];
            for (let i = 0; i < defaultData.length; i++) {
                let row = [];
                for (let j = 0; j < variables.length; j++) {
                    row.push(defaultData[i][j]);
                }
                X.push(row);
                y.push(classLabels[i] || `Groupe ${i % 3 + 1}`);
            }
            
            document.getElementById('afdLoading').style.display = 'block';
            document.getElementById('matrices_afd').innerHTML = '';
            document.getElementById('eigen_afd').innerHTML = '';
            document.getElementById('axes_afd').innerHTML = '';
            document.getElementById('centroids_afd').innerHTML = '';
            document.getElementById('projection_afd').innerHTML = '';
            document.getElementById('graph_afd').innerHTML = '';
            
            try {
                const response = await fetch('/calculate_afd', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        data: X,
                        variables: variables,
                        observation_names: observationNames,
                        class_labels: y
                    })
                });
                
                const result = await response.json();
                document.getElementById('afdLoading').style.display = 'none';
                
                if (result.success) {
                    afdResult = result;
                    displayAFDMatrices(result);
                    displayAFDEigen(result);
                    displayAFDAxes(result);
                    displayAFDCentroids(result);
                    displayAFDProjection(result);
                    displayAFDGraph(result);
                    showSection('afdResults');
                    showAlert('success', 'Analyse AFD terminée avec succès !');
                } else {
                    throw new Error(result.error);
                }
            } catch (error) {
                document.getElementById('afdLoading').style.display = 'none';
                showAlert('error', error.message);
            }
        }

        function displayAFDMatrices(result) {
            let html = '';
            
            // Matrice intra-classe W
            html += `<div class="matrix-3d-container">`;
            html += `<div class="matrix-3d-title"><i class="fas fa-border-all"></i> Matrice intra-classe W</div>`;
            html += `<div class="matrix-3d-formula">W = Σ_c Σ_{i∈c} (x_i - μ_c)(x_i - μ_c)ᵀ</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d">
                <thead><tr><th>Variables</th>${result.variables.map(v => `<th>${v}</th>`).join('')} </thead>
                <tbody>
                    ${result.W.map((row, i) => `
                        <tr>
                            <th>${result.variables[i]}</th>
                            ${row.map(cell => `<td>${formatNumber(cell)}</td>`).join('')}
                        </tr>
                    `).join('')}
                </tbody>
              </table></div></div>`;
            
            // Matrice inter-classe B
            html += `<div class="matrix-3d-container">`;
            html += `<div class="matrix-3d-title"><i class="fas fa-border-all"></i> Matrice inter-classe B</div>`;
            html += `<div class="matrix-3d-formula">B = Σ_c n_c (μ_c - μ_g)(μ_c - μ_g)ᵀ</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d">
                <thead><tr><th>Variables</th>${result.variables.map(v => `<th>${v}</th>`).join('')}</thead>
                <tbody>
                    ${result.B.map((row, i) => `
                        <tr>
                            <th>${result.variables[i]}</th>
                            ${row.map(cell => `<td>${formatNumber(cell)}</td>`).join('')}
                        </tr>
                    `).join('')}
                </tbody>
              </table></div></div>`;
            
            // Matrice W⁻¹B
            if (result.W_inv_B) {
                html += `<div class="matrix-3d-container">`;
                html += `<div class="matrix-3d-title"><i class="fas fa-times-circle"></i> Matrice W⁻¹B</div>`;
                html += `<div class="matrix-3d-formula">W⁻¹B = (W + εI)⁻¹ × B</div>`;
                html += `<div class="matrix-3d-wrapper"><table class="matrix-3d">
                    <thead><tr><th>Variables</th>${result.variables.map(v => `<th>${v}</th>`).join('')} </thead>
                    <tbody>
                        ${result.W_inv_B.map((row, i) => `
                            <tr>
                                <th>${result.variables[i]}</th>
                                ${row.map(cell => `<td style="${Math.abs(cell) > 1 ? 'background: var(--accent-gold); color: white;' : ''}">${formatNumber(cell)}</td>`).join('')}
                            </tr>
                        `).join('')}
                    </tbody>
                  </table></div></div>`;
            }
            
            document.getElementById('matrices_afd').innerHTML = html;
        }

        function displayAFDEigen(result) {
            let html = `<div class="matrix-3d-container">`;
            html += `<div class="matrix-3d-title"><i class="fas fa-chalkboard"></i> Valeurs propres λ</div>`;
            html += `<div style="display: flex; gap: 20px; justify-content: center; flex-wrap: wrap;">`;
            result.eigenvalues.forEach((val, idx) => {
                html += `<div class="badge-3d" style="background: var(--stat-gradient); color: white; font-size: 16px; padding: 12px 24px;">
                            λ${idx+1} = ${formatNumber(val)} (${formatNumber(result.explained_variance_ratio[idx]*100)}%)
                         </div>`;
            });
            html += `</div>`;
            
            if (result.diagonal_matrix && result.diagonal_matrix.length > 0) {
                html += `<div style="margin-top: 30px;"><div class="matrix-3d-title"><i class="fas fa-chalkboard"></i> Matrice diagonale Λ</div>`;
                html += `<div class="matrix-3d-formula">Λ = diag(λ₁, λ₂, ..., λₖ)</div>`;
                html += `<div class="matrix-3d-wrapper"><table class="matrix-3d">
                    <thead><tr><th></th>${Array.from({length: result.diagonal_matrix.length}, (_, i) => `<th>Axe ${i+1}</th>`).join('')}</thead>
                    <tbody>
                        ${result.diagonal_matrix.map((row, i) => `
                            <tr>
                                <th>Axe ${i+1}</th>
                                ${row.map((cell, j) => `<td class="${i === j ? 'diagonal-cell-highlight' : ''}">${formatNumber(cell)}</td>`).join('')}
                            </tr>
                        `).join('')}
                    </tbody>
                  </table></div></div>`;
            }
            html += `</div>`;
            
            document.getElementById('eigen_afd').innerHTML = html;
        }

        function displayAFDAxes(result) {
            let html = `<div class="matrix-3d-container"><div class="matrix-3d-title"><i class="fas fa-vector-square"></i> Axes discriminants (Vecteurs propres)</div>`;
            html += `<div class="matrix-3d-formula">v_k = vecteur propre associé à λ_k</div>`;
            html += `<div class="eigen-grid">`;
            for (let i = 0; i < result.axes.length; i++) {
                let vectorSet = "{ " + result.axes[i].map(c => formatNumber(c)).join(", ") + " }";
                html += `
                    <div class="eigen-card">
                        <div class="eigen-vector-name">Axe discriminant ${i+1}</div>
                        <div class="eigen-vector-set">${vectorSet}</div>
                        <div class="eigen-values-list">
                            ${result.variables.map((v, idx) => `
                                <div class="eigen-value-item">
                                    <span class="var-name">${v}</span>
                                    <span class="var-coef">${formatNumber(result.axes[i][idx])}</span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                `;
            }
            html += `</div></div>`;
            
            document.getElementById('axes_afd').innerHTML = html;
        }

        function displayAFDCentroids(result) {
            let html = `<div class="matrix-3d-container"><div class="matrix-3d-title"><i class="fas fa-chart-line"></i> Centroïdes projetés</div>`;
            html += `<div class="matrix-3d-formula">ψ_c = μ_cᵀ × A</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d"><thead><tr><th>Groupe</th>${result.axes[0].map((_, i) => `<th>Axe ${i+1}</th>`).join('')}</thead><tbody>`;
            for (let c in result.centroids_proj) {
                html += `<tr><th><span class="badge-3d" style="background: var(--accent-primary); color: white;">${c}</span></th>${result.centroids_proj[c].map(v => `<td>${formatNumber(v)}</td>`).join('')}</tr>`;
            }
            html += `</tbody></table></div></div>`;
            
            document.getElementById('centroids_afd').innerHTML = html;
        }

        function displayAFDProjection(result) {
            let html = `<div class="matrix-3d-container"><div class="matrix-3d-title"><i class="fas fa-chart-line"></i> Projection des individus</div>`;
            html += `<div class="matrix-3d-formula">C = X × A</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d"><thead><tr><th>Individu</th><th>Classe</th>${result.axes[0].map((_, i) => `<th>Axe ${i+1}</th>`).join('')}</thead><tbody>`;
            for (let i = 0; i < result.projection_data.length; i++) {
                html += `｜DSML｜
                    <th>${result.observation_names[i]}</th>
                    <td><span class="badge-3d" style="background: var(--accent-primary); color: white;">${result.projection_classes[i]}</span></td>
                    ${result.projection_data[i].map(v => `<td>${formatNumber(v)}</td>`).join('')}
                </tr>`;
            }
            html += `</tbody></table></div></div>`;
            
            document.getElementById('projection_afd').innerHTML = html;
        }

        function displayAFDGraph(result) {
            let html = `<div class="afd-projection-plot" id="afdProjectionPlot"></div>`;
            document.getElementById('graph_afd').innerHTML = html;
            createAFDProjectionPlot(result);
        }

        function createAFDProjectionPlot(result) {
            const colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F', '#FF9F7C', '#B5EAD7'];
            
            let traces = [];
            let uniqueClasses = [...new Set(result.projection_classes)];
            
            for (let i = 0; i < uniqueClasses.length; i++) {
                const className = uniqueClasses[i];
                const indices = result.projection_classes.map((c, idx) => c === className ? idx : -1).filter(idx => idx !== -1);
                const xVals = indices.map(idx => result.projection_data[idx][0]);
                const yVals = indices.map(idx => result.projection_data[idx][1]);
                const texts = indices.map(idx => result.observation_names[idx]);
                
                traces.push({
                    x: xVals,
                    y: yVals,
                    mode: 'markers+text',
                    text: texts,
                    textposition: 'top center',
                    name: `Groupe ${className}`,
                    marker: { size: 14, color: colors[i % colors.length], line: { color: 'white', width: 2 }, symbol: 'circle' },
                    type: 'scatter'
                });
                
                const centroid = result.centroids_proj[className];
                if (centroid && centroid.length >= 2) {
                    traces.push({
                        x: [centroid[0]],
                        y: [centroid[1]],
                        mode: 'markers',
                        name: `Centroïde ${className}`,
                        marker: { size: 20, color: colors[i % colors.length], symbol: 'x', line: { color: 'black', width: 2 } },
                        type: 'scatter',
                        showlegend: false
                    });
                }
            }
            
            const layout = {
                title: { text: 'Projection des données sur les axes discriminants', font: { size: 16 } },
                xaxis: { title: `Axe discriminant 1 (${formatNumber(result.explained_variance_ratio[0]*100)}%)`, gridcolor: 'rgba(128,128,128,0.2)' },
                yaxis: { title: `Axe discriminant 2 (${formatNumber(result.explained_variance_ratio[1]*100)}%)`, gridcolor: 'rgba(128,128,128,0.2)' },
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                hovermode: 'closest',
                legend: { orientation: 'v', x: 1.05, y: 1, xanchor: 'left' }
            };
            
            Plotly.newPlot('afdProjectionPlot', traces, layout, { responsive: true });
        }

        async function exportAFDResults() {
            if (!afdResult) {
                showAlert('error', 'Aucun résultat AFD à exporter');
                return;
            }
            try {
                const response = await fetch('/export_afd', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(afdResult)
                });
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `afd_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export AFD terminé !');
                }
            } catch (error) {
                showAlert('error', error.message);
            }
        }

        // ========== FONCTIONS ACP ==========
        
        async function calculatePCA() {
            if (defaultData.length < 2 || variables.length < 2) {
                showAlert('error', 'Minimum 2 lignes et 2 colonnes requises');
                return;
            }
            
            showSection('pcaCalculation');
            document.getElementById('loading').style.display = 'block';
            document.getElementById('varsSection').classList.add('hidden');
            
            try {
                const response = await fetch('/calculate_pca', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        data: defaultData,
                        variables: variables,
                        observation_names: observationNames,
                        acp_type: acpType,
                        data_type: dataType,
                        selection_criteria: selectionCriteria,
                        threshold: 80
                    })
                });
                
                const result = await response.json();
                
                if (result.success) {
                    pcaResult = result;
                    displayVariableCards(result);
                    displayResults(result);
                    updateCharts(result);
                    
                    if (acpType === 'non-normee') {
                        await calculateContributions();
                    }
                    
                    document.getElementById('matrixCount').textContent = acpType === 'normee' ? '3' : (dataType === 'homogeneous' ? '3' : '4');
                    document.getElementById('eigenCount').textContent = result.selected_indices.length;
                    document.getElementById('exportAllBtn').style.display = 'inline-flex';
                    
                    setTimeout(() => showSection('dashboardCard'), 1000);
                    showAlert('success', 'Analyse ACP terminée avec succès !');
                } else {
                    throw new Error(result.error);
                }
            } catch (error) {
                showAlert('error', error.message);
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }

        async function calculateContributions() {
            try {
                const response = await fetch('/calculate_contributions', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        data: defaultData,
                        variables: variables,
                        observation_names: observationNames,
                        data_type: dataType
                    })
                });
                const result = await response.json();
                if (result.success) {
                    pcaResult.contributions = result.contributions;
                    pcaResult.cos2 = result.cos2;
                }
            } catch (error) {
                console.error('Erreur calcul contributions:', error);
            }
        }

        function displayVariableCards(result) {
            const container = document.getElementById('varsContainer');
            let html = '';
            for (let i = 0; i < result.variables.length; i++) {
                html += `
                    <div class="var-card" onclick="showVarDetails(${i})" id="varCard_${i}">
                        <div class="var-icon"><i class="fas fa-chart-bar"></i></div>
                        <div class="var-name">${result.variables[i]}</div>
                        <div class="var-hint">Cliquez pour voir les détails</div>
                    </div>
                `;
            }
            container.innerHTML = html;
            document.getElementById('varsSection').classList.remove('hidden');
        }

        function showVarDetails(index) {
            if (!pcaResult) return;
            currentVarIndex = index;
            document.querySelectorAll('.var-card').forEach((card, i) => {
                card.classList.toggle('active', i === index);
            });
            document.getElementById('varDetailsTitle').textContent = `Variable ${pcaResult.variables[index]}`;
            const mean = pcaResult.mean[index];
            const std = pcaResult.std[index];
            const variance = std * std;
            const sum = mean * defaultData.length;
            const statsGrid = document.getElementById('varStatsGrid');
            statsGrid.innerHTML = `
                <div class="var-stat-card">
                    <div class="var-stat-label">Moyenne</div>
                    <div class="var-stat-value">${formatNumber(mean)}</div>
                    <div class="var-stat-symbol">μ (mu)</div>
                </div>
                <div class="var-stat-card">
                    <div class="var-stat-label">Écart-type</div>
                    <div class="var-stat-value">${formatNumber(std)}</div>
                    <div class="var-stat-symbol">σ (sigma)</div>
                </div>
                <div class="var-stat-card">
                    <div class="var-stat-label">Variance</div>
                    <div class="var-stat-value">${formatNumber(variance)}</div>
                    <div class="var-stat-symbol">σ²</div>
                </div>
                <div class="var-stat-card">
                    <div class="var-stat-label">Somme</div>
                    <div class="var-stat-value">${formatNumber(sum)}</div>
                    <div class="var-stat-symbol">Σ (sigma)</div>
                </div>
            `;
            document.getElementById('varDetailsPanel').classList.add('active');
        }

        function closeVarDetails() {
            document.getElementById('varDetailsPanel').classList.remove('active');
            document.querySelectorAll('.var-card').forEach(card => {
                card.classList.remove('active');
            });
            currentVarIndex = -1;
        }

        function createMatrix3D(matrix, rowLabels, colLabels, matrixName, formula = null) {
            let html = `<div class="matrix-3d-container">`;
            html += `<div class="matrix-3d-title"><i class="fas fa-table" style="color: var(--accent-primary);"></i> ${matrixName}</div>`;
            if (formula) html += `<div class="matrix-3d-formula">${formula}</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d">
                <thead><tr><th></th>${colLabels.map(label => `<th>${label}</th>`).join('')}</thead>
                <tbody>
                    ${matrix.map((row, i) => `<tr>
                        <th>${rowLabels[i] || i+1}</th>
                        ${row.map(cell => `<td>${formatNumber(cell)}</td>`).join('')}
                    </tr>`).join('')}
                </tbody>
            </table></div></div>`;
            return html;
        }

        function loadMatricesContent() {
            if (!pcaResult) return;
            let html = '';
            html += createMatrix3D(pcaResult.original_data, pcaResult.observation_names || Array.from({length: pcaResult.original_data.length}, (_, i) => `Ind ${i+1}`), pcaResult.variables, 'Matrice X');
            if (acpType === 'normee') {
                html += createMatrix3D(pcaResult.Z, pcaResult.observation_names || Array.from({length: pcaResult.Z.length}, (_, i) => `Ind ${i+1}`), pcaResult.variables, 'Matrice Z (Standardisée)', 'Z = (X - μ) / σ');
                html += createMatrix3D(pcaResult.R, pcaResult.variables, pcaResult.variables, 'Matrice R (Corrélation)', 'R = (1/(n-1)) ZᵀZ');
            } else {
                html += createMatrix3D(pcaResult.X_c, pcaResult.observation_names || Array.from({length: pcaResult.X_c.length}, (_, i) => `Ind ${i+1}`), pcaResult.variables, 'Matrice Xc (Centrée)', 'Xc = X - μ');
                if (dataType === 'heterogeneous') {
                    html += createMatrix3D(pcaResult.metric_matrix, pcaResult.variables, pcaResult.variables, 'Matrice M (Métrique)', 'M = diag(1/σ₁², ..., 1/σₚ²)');
                    html += createMatrix3D(pcaResult.V_metric, pcaResult.variables, pcaResult.variables, 'Matrice V_M = M·V', 'V_M = M × V');
                } else {
                    html += createMatrix3D(pcaResult.V, pcaResult.variables, pcaResult.variables, 'Matrice V (Variance-Covariance)', 'V = (1/n) XcᵀXc');
                }
            }
            document.getElementById('matricesContent').innerHTML = html;
        }

        function loadEigenContent() {
            if (!pcaResult) return;
            const totalTrace = pcaResult.eigenvalues.reduce((a, b) => a + b, 0);
            let html = `<div class="matrix-3d-container">`;
            html += `<div class="matrix-3d-title"><i class="fas fa-wave-square" style="color: var(--accent-primary);"></i> Valeurs Propres (Eigenvalues)</div>`;
            html += `<div class="matrix-3d-formula">|${acpType === 'normee' ? 'R' : (dataType === 'homogeneous' ? 'V' : 'V_M')} - λI| = 0</div>`;
            html += `<div style="display: flex; flex-wrap: wrap; gap: 20px; justify-content: center; width: 100%;">`;
            pcaResult.eigenvalues.forEach((value, i) => {
                const percentage = (value / totalTrace * 100);
                const isSelected = pcaResult.selected_indices.includes(i);
                const statusColor = isSelected ? 'var(--accent-success)' : 'var(--accent-danger)';
                const statusText = isSelected ? 'RETENUE' : 'REJETÉE';
                html += `<div class="var-stat-card" style="min-width: 160px; ${isSelected ? 'border: 2px solid var(--accent-success);' : 'border: 2px solid var(--accent-danger); opacity: 0.8;'}">
                    <div class="var-stat-label">λ${i+1}</div>
                    <div class="var-stat-value" style="color: var(--accent-primary); font-size: 24px;">${formatNumber(value)}</div>
                    <div style="font-size: 12px; color: var(--text-secondary); margin: 5px 0;">${formatNumber(percentage)}%</div>
                    <div style="font-size: 11px; padding: 4px 12px; border-radius: 20px; background: ${statusColor}; color: white; font-weight: 700; display: inline-block;">${statusText}</div>
                </div>`;
            });
            html += `</div></div>`;
            if (pcaResult.selected_indices && pcaResult.selected_indices.length > 0) {
                html += `<div class="matrix-3d-container" style="margin-top: 30px;">`;
                html += `<div class="matrix-3d-title"><i class="fas fa-vector-square" style="color: var(--accent-primary);"></i> Vecteurs Propres (Eigenvectors) - Axes Retenus</div>`;
                html += `<div class="matrix-3d-formula">A × v = λ × v</div>`;
                html += `<div class="eigen-grid">`;
                for (let idx = 0; idx < pcaResult.selected_indices.length; idx++) {
                    const j = pcaResult.selected_indices[idx];
                    let vectorCoeffs = [];
                    for (let i = 0; i < pcaResult.variables.length; i++) vectorCoeffs.push(pcaResult.eigenvectors[j][i]);
                    let vectorSetString = "{ " + vectorCoeffs.map(c => formatNumber(c)).join(", ") + " }";
                    html += `<div class="eigen-card"><div class="eigen-vector-name"><i class="fas fa-arrow-right" style="margin-right: 8px;"></i> V${j+1} = ${vectorSetString}</div><div class="eigen-values-list">`;
                    for (let i = 0; i < pcaResult.variables.length; i++) {
                        let coef = pcaResult.eigenvectors[j][i];
                        let highlightStyle = (Math.abs(coef) > 0.7) ? 'color: var(--accent-gold); font-weight: 800;' : '';
                        html += `<div class="eigen-value-item"><span class="var-name">${pcaResult.variables[i]}</span><span class="var-coef" style="${highlightStyle}">${formatNumber(coef)}</span></div>`;
                    }
                    html += `</div></div>`;
                }
                html += `</div></div>`;
            }
            document.getElementById('eigenContent').innerHTML = html;
        }

        function loadComponentsContent() {
            if (!pcaResult) return;
            const numComponents = pcaResult.principal_components[0].length;
            let html = `<div class="matrix-3d-container"><div class="matrix-3d-title"><i class="fas fa-cube" style="color: var(--accent-primary);"></i> Composantes Principales C</div>`;
            html += `<div class="matrix-3d-formula">${acpType === 'normee' ? 'C = Z × V' : (dataType === 'homogeneous' ? 'C = Xc × V' : 'C = Xc × M × V')}</div>`;
            html += `<div class="matrix-3d-wrapper"><table class="matrix-3d"><thead><tr><th>Ind</th>${Array.from({length: numComponents}, (_, i) => `<th>CP${i+1}</th>`).join('')}</thead><tbody>`;
            html += pcaResult.principal_components.map((row, i) => `<tr><th>${pcaResult.observation_names ? pcaResult.observation_names[i] : (i+1)}</th>${row.map(cell => `<td>${formatNumber(cell)}</td>`).join('')}</tr>`).join('');
            html += `</tbody></table></div></div>`;
            document.getElementById('componentsContent').innerHTML = html;
        }

        function loadContributionsContent() {
            if (!pcaResult) return;
            if (acpType === 'normee') {
                document.getElementById('contribNormeeMessage').style.display = 'block';
                document.getElementById('contribContent').classList.add('hidden');
                return;
            } else {
                document.getElementById('contribNormeeMessage').style.display = 'none';
                document.getElementById('contribContent').classList.remove('hidden');
            }
            if (!pcaResult.contributions || !pcaResult.cos2) calculateContributionsFromResult();
            const numComponents = pcaResult.selected_eigenvalues.length;
            const numIndividus = pcaResult.principal_components.length;
            document.getElementById('contribTableTitle').textContent = contributionMethod === 'relative' ? 'Contributions Relatives (CTR)' : 'COS² (Qualité)';
            const contribData = contributionMethod === 'relative' ? pcaResult.contributions : pcaResult.cos2;
            let headerHtml = '<tr><th>Individu</th>';
            for (let j = 0; j < numComponents; j++) headerHtml += `<th>CP${j+1}</th>`;
            headerHtml += '<th>Total</th></tr>';
            document.getElementById('contribTableHead').innerHTML = headerHtml;
            let html = '';
            for (let i = 0; i < numIndividus; i++) {
                html += '<tr>';
                html += `<td style="font-weight: 700; color: var(--accent-primary);">${pcaResult.observation_names ? pcaResult.observation_names[i] : (i+1)}</td>`;
                let total = 0;
                for (let j = 0; j < numComponents; j++) {
                    const value = contribData[i][j];
                    total += value;
                    const highlight = value > (contributionMethod === 'relative' ? 0.1 : 0.5) ? 'style="background: var(--stat-gradient); color: white; font-weight: 700; border-radius: 8px;"' : '';
                    html += `<td ${highlight}>${formatNumber(value)}</td>`;
                }
                html += `<td style="font-weight: 800; color: var(--accent-primary);">${formatNumber(total)}</td>`;
                html += `</tr>`;
            }
            document.getElementById('contribTableBody').innerHTML = html;
            document.getElementById('contribTableContainer').classList.remove('hidden');
        }

        function calculateContributionsFromResult() {
            const n = pcaResult.principal_components.length;
            const p = pcaResult.selected_eigenvalues.length;
            const contributions = [];
            for (let i = 0; i < n; i++) {
                const row = [];
                for (let j = 0; j < p; j++) row.push((1/n) * Math.pow(pcaResult.principal_components[i][j], 2) / pcaResult.selected_eigenvalues[j]);
                contributions.push(row);
            }
            pcaResult.contributions = contributions;
            const cos2 = [];
            for (let i = 0; i < n; i++) {
                let d2 = 0;
                if (dataType === 'homogeneous') {
                    for (let j = 0; j < pcaResult.X_c[i].length; j++) d2 += Math.pow(pcaResult.X_c[i][j], 2);
                } else {
                    for (let j = 0; j < pcaResult.X_c[i].length; j++) {
                        for (let k = 0; k < pcaResult.X_c[i].length; k++) d2 += pcaResult.X_c[i][j] * pcaResult.metric_matrix[j][k] * pcaResult.X_c[i][k];
                    }
                }
                if (d2 == 0) d2 = 1e-10;
                const row = [];
                for (let j = 0; j < p; j++) row.push(Math.pow(pcaResult.principal_components[i][j], 2) / d2);
                cos2.push(row);
            }
            pcaResult.cos2 = cos2;
        }

        function displayResults(result) {
            const typeText = acpType === 'normee' ? 'Normée' : 'Non Normée';
            const dataTypeText = acpType === 'non-normee' ? (dataType === 'homogeneous' ? ' (Homogène)' : ' (Hétérogène)') : '';
            const totalTrace = result.eigenvalues.reduce((a, b) => a + b, 0);
            document.getElementById('resultsContent').innerHTML = `<div class="info-3d-box" style="text-align: center;"><div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 30px;"><div><div style="font-size: 12px; color: var(--text-secondary); margin-bottom: 8px; font-weight: 700; text-transform: uppercase;">Type d'ACP</div><div style="font-size: 20px; font-weight: 800; color: var(--accent-primary);">${typeText}${dataTypeText}</div></div><div><div style="font-size: 12px; color: var(--text-secondary); margin-bottom: 8px; font-weight: 700; text-transform: uppercase;">Axes Retenus</div><div style="font-size: 20px; font-weight: 800; color: var(--accent-primary);">${result.selected_indices.length} / ${result.eigenvalues.length}</div></div><div><div style="font-size: 12px; color: var(--text-secondary); margin-bottom: 8px; font-weight: 700; text-transform: uppercase;">Variance Expliquée</div><div style="font-size: 20px; font-weight: 800; color: var(--accent-primary);">${formatNumber(result.explained_variance / totalTrace * 100)}%</div></div></div></div>`;
        }

        function updateCharts(result) {
            const textColor = isDarkMode ? '#f1f5f9' : '#1e293b';
            const gridColor = isDarkMode ? 'rgba(255,255,255,0.1)' : 'rgba(0,0,0,0.1)';
            const primaryColor = getComputedStyle(document.body).getPropertyValue('--accent-primary').trim() || '#6366f1';
            const accentColor = '#f59e0b';
            const totalTrace = result.eigenvalues.reduce((a, b) => a + b, 0);
            if (result.eigenvalues) {
                const isSelected = result.eigenvalues.map((_, i) => result.selected_indices.includes(i));
                Plotly.newPlot('screePlot', [{x: result.eigenvalues.map((_, i) => `CP${i+1}`), y: result.eigenvalues, type: 'bar', marker: {color: isSelected.map(sel => sel ? primaryColor : (isDarkMode ? 'rgba(99, 102, 241, 0.3)' : 'rgba(99, 102, 241, 0.3)')), line: {color: isSelected.map(sel => sel ? accentColor : 'transparent'), width: 3}}}], {title: {text: 'Valeurs Propres (Scree Plot)', font: {color: textColor, size: 20, family: 'Inter'}}, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {color: textColor, family: 'Inter'}, xaxis: {title: 'Composantes', gridcolor: gridColor, tickfont: {size: 12}}, yaxis: {title: 'Valeur Propre λ', gridcolor: gridColor, tickfont: {size: 12}}, margin: {t: 50, b: 50, l: 60, r: 40}}, {responsive: true});
            }
            if (result.correlation_matrix) {
                const traces = [];
                const theta = Array.from({length: 100}, (_, i) => i * 2 * Math.PI / 99);
                const circleX = theta.map(t => Math.cos(t));
                const circleY = theta.map(t => Math.sin(t));
                traces.push({x: circleX, y: circleY, mode: 'lines', line: {color: primaryColor, dash: 'dash', width: 2}, hoverinfo: 'none', name: 'Cercle unité'});
                traces.push({x: [-1.2, 1.2], y: [0, 0], mode: 'lines', line: {color: gridColor, width: 1}, hoverinfo: 'none', showlegend: false});
                traces.push({x: [0, 0], y: [-1.2, 1.2], mode: 'lines', line: {color: gridColor, width: 1}, hoverinfo: 'none', showlegend: false});
                const innerX = theta.map(t => 0.5 * Math.cos(t));
                const innerY = theta.map(t => 0.5 * Math.sin(t));
                traces.push({x: innerX, y: innerY, mode: 'lines', line: {color: gridColor, dash: 'dot', width: 1}, hoverinfo: 'none', showlegend: false});
                for (let i = 0; i < result.correlation_matrix.length && i < result.variables.length; i++) {
                    const row = result.correlation_matrix[i];
                    if (row.length >= 2) {
                        let xVal = Math.max(-1, Math.min(1, row[0]));
                        let yVal = Math.max(-1, Math.min(1, row[1]));
                        const angle = Math.atan2(yVal, xVal);
                        traces.push({x: [0, xVal], y: [0, yVal], mode: 'lines+markers+text', text: ['', result.variables[i]], textposition: 'top center', textfont: {color: textColor, size: 12, weight: 'bold'}, line: {color: accentColor, width: 3}, marker: {size: 10, color: primaryColor, line: {color: 'white', width: 2}, symbol: 'arrow', angleref: 'previous', angle: angle * 180 / Math.PI}, name: result.variables[i], showlegend: true});
                    }
                }
                Plotly.newPlot('correlationCircle', traces, {title: {text: 'Cercle de Corrélation', font: {color: textColor, size: 20, family: 'Inter'}}, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {color: textColor, family: 'Inter'}, xaxis: {range: [-1.2, 1.2], gridcolor: gridColor, zerolinecolor: primaryColor, zerolinewidth: 2, scaleanchor: 'y', scaleratio: 1, constrain: 'domain', title: 'Dimension 1'}, yaxis: {range: [-1.2, 1.2], gridcolor: gridColor, zerolinecolor: primaryColor, zerolinewidth: 2, constrain: 'domain', title: 'Dimension 2'}, showlegend: true, legend: {orientation: 'v', x: 1.05, y: 1, xanchor: 'left', bgcolor: isDarkMode ? 'rgba(30, 41, 59, 0.7)' : 'rgba(255, 255, 255, 0.7)'}, margin: {t: 50, b: 50, l: 60, r: 100}}, {responsive: true});
            }
            if (result.principal_components && result.principal_components[0].length >= 2) {
                const xValues = result.principal_components.map(row => row[0]);
                const yValues = result.principal_components.map(row => row[1]);
                Plotly.newPlot('scatterPlot', [{x: xValues, y: yValues, mode: 'markers+text', text: result.observation_names || xValues.map((_, i) => `Ind ${i+1}`), textposition: 'top center', textfont: {color: textColor, size: 11}, marker: {size: 14, color: primaryColor, line: {color: 'white', width: 3}}}], {title: {text: 'Nuage des Individus', font: {color: textColor, size: 20, family: 'Inter'}}, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {color: textColor, family: 'Inter'}, xaxis: {title: 'CP1', gridcolor: gridColor, zerolinecolor: primaryColor, zerolinewidth: 2}, yaxis: {title: 'CP2', gridcolor: gridColor, zerolinecolor: primaryColor, zerolinewidth: 2}, margin: {t: 50, b: 50, l: 60, r: 40}}, {responsive: true});
            }
            if (result.eigenvalues) {
                const labels = result.eigenvalues.map((_, i) => `CP${i+1}`);
                const values = result.eigenvalues.map(v => (v / totalTrace * 100));
                const isSelected = result.eigenvalues.map((_, i) => result.selected_indices.includes(i));
                const selectedColors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F'];
                const grayColors = ['#B0B0B0', '#A0A0A0', '#909090', '#808080', '#707070', '#606060', '#505050', '#404040'];
                const pieColors = values.map((_, i) => isSelected[i] ? selectedColors[i % selectedColors.length] : grayColors[i % grayColors.length]);
                const pieData = [{values: values, labels: labels, type: 'pie', hole: 0.4, textinfo: 'label+percent', textposition: 'outside', automargin: true, marker: {colors: pieColors, line: {color: isDarkMode ? '#1e293b' : '#ffffff', width: 3}}, textfont: {size: 14, color: textColor, family: 'Inter'}, insidetextorientation: 'horizontal', hovertemplate: '<b>%{label}</b><br>Variance: %{percent:.1%}<br>Valeur: %{value:.2f}%<extra></extra>', rotation: 45, pull: isSelected.map(sel => sel ? 0.05 : 0), opacity: 0.95}];
                const pie3DEffect = {values: values, labels: labels, type: 'pie', hole: 0.35, textinfo: 'none', hoverinfo: 'none', marker: {colors: pieColors.map(c => c + '40'), line: {color: 'transparent', width: 0}}, domain: {x: [0.02, 0.98], y: [0.02, 0.98]}, showlegend: false, opacity: 0.3};
                const pieLayout = {title: {text: 'Variance Expliquée (3D Pie Chart)', font: {color: textColor, size: 20, family: 'Inter'}}, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {color: textColor, family: 'Inter'}, showlegend: true, legend: {orientation: 'v', y: 0.5, x: 1.05, xanchor: 'left', yanchor: 'middle', font: {size: 12, color: textColor}, bgcolor: isDarkMode ? 'rgba(30, 41, 59, 0.7)' : 'rgba(255, 255, 255, 0.7)', bordercolor: isDarkMode ? 'rgba(255,255,255,0.1)' : 'rgba(0,0,0,0.1)', borderwidth: 1}, margin: {t: 60, b: 40, l: 40, r: 120}, annotations: [{text: '<b>' + result.selected_indices.length + ' CPs</b><br>Retenues', x: 0.5, y: 0.5, font: {size: 16, color: '#10b981', family: 'Inter'}, showarrow: false}]};
                Plotly.newPlot('variancePlot', [pie3DEffect, pieData[0]], pieLayout, {responsive: true});
            }
        }

        function newAnalysis() {
            pcaResult = null;
            afdResult = null;
            currentVarIndex = -1;
            document.getElementById('exportAllBtn').style.display = 'none';
            showSection('algorithmSelection');
        }

        async function exportAllMatrices() {
            if (pcaResult) await exportAllMatricesPCA();
            else if (afdResult && analysisMethod === 'afd') await exportAFDResults();
        }

        async function exportAllMatricesPCA() {
            try {
                const response = await fetch('/export_all_matrices', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pca_result: pcaResult, acp_type: acpType, data_type: dataType})});
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `pca_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export terminé !');
                }
            } catch (error) { showAlert('error', error.message); }
        }

        async function exportMatrices() {
            if (!pcaResult) { showAlert('error', 'Aucune analyse ACP effectuée'); return; }
            try {
                const response = await fetch('/export_matrices', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pca_result: pcaResult, acp_type: acpType, data_type: dataType})});
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `matrices_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export terminé !');
                }
            } catch (error) { showAlert('error', error.message); }
        }

        async function exportEigen() {
            if (!pcaResult) { showAlert('error', 'Aucune analyse ACP effectuée'); return; }
            try {
                const response = await fetch('/export_eigen', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pca_result: pcaResult})});
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `eigen_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export terminé !');
                }
            } catch (error) { showAlert('error', error.message); }
        }

        async function exportComponents() {
            if (!pcaResult) { showAlert('error', 'Aucune analyse ACP effectuée'); return; }
            try {
                const response = await fetch('/export_components', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pca_result: pcaResult})});
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `components_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export terminé !');
                }
            } catch (error) { showAlert('error', error.message); }
        }

        async function exportContributions() {
            if (!pcaResult || acpType === 'normee') { showAlert('error', 'Contributions disponibles uniquement pour ACP Non Normée'); return; }
            try {
                const response = await fetch('/export_contributions', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pca_result: pcaResult, contribution_method: contributionMethod})});
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `contributions_export_${new Date().toISOString().slice(0,19)}.xlsx`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    showAlert('success', 'Export terminé !');
                }
            } catch (error) { showAlert('error', error.message); }
        }
    </script>
</body>
</html>
'''


# ============================================================================
# PCA ANALYZER CLASS
# ============================================================================

class PCAAnalyzer:
    @staticmethod
    def calculate_pca_normee(X, variables, observation_names=None, selection_criteria='kaiser', threshold=80):
        try:
            if np.any(np.isnan(X)):
                for col in range(X.shape[1]):
                    col_data = X[:, col]
                    nan_mask = np.isnan(col_data)
                    if np.any(nan_mask):
                        col_data[nan_mask] = np.nanmean(col_data)
                        X[:, col] = col_data
            
            if X.shape[0] < 2 or X.shape[1] < 2:
                raise ValueError("Minimum 2 lignes et 2 colonnes requises")
            
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0, ddof=1)
            std[std == 0] = 1e-10
            Z = (X - mean) / std
            
            n = X.shape[0]
            R = (1/(n-1)) * np.dot(Z.T, Z) if n > 1 else np.dot(Z.T, Z)
            R = (R + R.T) / 2
            np.fill_diagonal(R, 1.0)
            
            eigenvalues, eigenvectors = np.linalg.eig(R)
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
            
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            
            trace = np.sum(eigenvalues)
            
            selected_indices = []
            if selection_criteria == 'kaiser':
                for i, val in enumerate(eigenvalues):
                    if val > 1:
                        selected_indices.append(i)
                    else:
                        break
            else:
                cumsum = 0
                for i, val in enumerate(eigenvalues):
                    cumsum += val
                    selected_indices.append(i)
                    if (cumsum / trace) >= (threshold / 100):
                        break
            
            if not selected_indices:
                selected_indices = [0]
            
            selected_eigenvalues = eigenvalues[selected_indices]
            selected_eigenvectors = eigenvectors[:, selected_indices]
            
            for i in range(len(selected_indices)):
                norm2 = np.dot(selected_eigenvectors[:, i], selected_eigenvectors[:, i])
                if norm2 > 0:
                    selected_eigenvectors[:, i] = selected_eigenvectors[:, i] / np.sqrt(norm2)
            
            principal_components = np.array([np.dot(Z, selected_eigenvectors[:, i]) for i in range(len(selected_indices))]).T
            
            correlation_matrix = np.zeros((X.shape[1], len(selected_indices)))
            for j in range(len(selected_indices)):
                correlation_matrix[:, j] = np.sqrt(selected_eigenvalues[j]) * selected_eigenvectors[:, j]
            
            def format_array(arr):
                if isinstance(arr, np.ndarray):
                    return arr.tolist()
                return arr
            
            return {
                'success': True,
                'acp_type': 'normee',
                'original_data': format_array(X),
                'variables': variables,
                'observation_names': observation_names if observation_names else [str(i+1) for i in range(X.shape[0])],
                'mean': format_array(mean),
                'std': format_array(std),
                'Z': format_array(Z),
                'R': format_array(R),
                'eigenvalues': format_array(eigenvalues),
                'eigenvectors': format_array(eigenvectors.T),
                'selected_indices': selected_indices,
                'selected_eigenvalues': format_array(selected_eigenvalues),
                'selected_eigenvectors': format_array(selected_eigenvectors.T),
                'principal_components': format_array(principal_components),
                'correlation_matrix': format_array(correlation_matrix),
                'total_variance': float(trace),
                'explained_variance': float(np.sum(selected_eigenvalues))
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e), 'traceback': traceback.format_exc()}
    
    @staticmethod
    def calculate_pca_non_normee(X, variables, observation_names=None, data_type='homogeneous', threshold=80):
        try:
            if np.any(np.isnan(X)):
                for col in range(X.shape[1]):
                    col_data = X[:, col]
                    nan_mask = np.isnan(col_data)
                    if np.any(nan_mask):
                        col_data[nan_mask] = np.nanmean(col_data)
                        X[:, col] = col_data
            
            if X.shape[0] < 2 or X.shape[1] < 2:
                raise ValueError("Minimum 2 lignes et 2 colonnes requises")
            
            mean = np.mean(X, axis=0)
            X_c = X - mean
            std = np.std(X, axis=0, ddof=1)
            std[std == 0] = 1e-10
            
            n = X.shape[0]
            V = (1/n) * np.dot(X_c.T, X_c)
            V = (V + V.T) / 2
            
            metric_matrix = None
            matrix_to_analyze = V
            
            if data_type == 'heterogeneous':
                diag = V.diagonal()
                inv_diag = np.where(diag != 0, 1.0/diag, 0.0)
                metric_matrix = np.diag(inv_diag)
                matrix_to_analyze = np.dot(metric_matrix, V)
                matrix_to_analyze = (matrix_to_analyze + matrix_to_analyze.T) / 2
            
            eigenvalues, eigenvectors = np.linalg.eig(matrix_to_analyze)
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
            
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            
            trace = np.sum(eigenvalues)
            
            cumsum = 0
            selected_indices = []
            for i, val in enumerate(eigenvalues):
                cumsum += val
                selected_indices.append(i)
                if (cumsum / trace) >= (threshold / 100):
                    break
            
            if not selected_indices:
                selected_indices = [0]
            
            selected_eigenvalues = eigenvalues[selected_indices]
            selected_eigenvectors = eigenvectors[:, selected_indices]
            
            for i in range(len(selected_indices)):
                if data_type == 'heterogeneous' and metric_matrix is not None:
                    norm2 = np.dot(np.dot(selected_eigenvectors[:, i].T, metric_matrix), selected_eigenvectors[:, i])
                    if norm2 > 0:
                        selected_eigenvectors[:, i] = selected_eigenvectors[:, i] / np.sqrt(norm2)
                else:
                    norm2 = np.dot(selected_eigenvectors[:, i].T, selected_eigenvectors[:, i])
                    if norm2 > 0:
                        selected_eigenvectors[:, i] = selected_eigenvectors[:, i] / np.sqrt(norm2)
            
            principal_components = []
            for i in range(len(selected_indices)):
                if data_type == 'homogeneous':
                    produit = np.dot(X_c, selected_eigenvectors[:, i])
                else:
                    produit = np.dot(X_c, np.dot(metric_matrix, selected_eigenvectors[:, i]))
                principal_components.append(produit)
            
            principal_components = np.array(principal_components).T
            
            correlation_matrix = np.zeros((X.shape[1], len(selected_indices)))
            for j in range(len(selected_indices)):
                for i in range(X.shape[1]):
                    if std[i] > 0:
                        correlation_matrix[i, j] = np.sqrt(selected_eigenvalues[j]) * selected_eigenvectors[i, j] / std[i]
                    else:
                        correlation_matrix[i, j] = 0
            
            def format_array(arr):
                if isinstance(arr, np.ndarray):
                    return arr.tolist()
                return arr
            
            result = {
                'success': True,
                'acp_type': 'non_normee',
                'data_type': data_type,
                'original_data': format_array(X),
                'variables': variables,
                'observation_names': observation_names if observation_names else [str(i+1) for i in range(X.shape[0])],
                'mean': format_array(mean),
                'std': format_array(std),
                'X_c': format_array(X_c),
                'V': format_array(V),
                'eigenvalues': format_array(eigenvalues),
                'eigenvectors': format_array(eigenvectors.T),
                'selected_indices': selected_indices,
                'selected_eigenvalues': format_array(selected_eigenvalues),
                'selected_eigenvectors': format_array(selected_eigenvectors.T),
                'principal_components': format_array(principal_components),
                'correlation_matrix': format_array(correlation_matrix),
                'total_variance': float(trace),
                'explained_variance': float(np.sum(selected_eigenvalues))
            }
            
            if data_type == 'heterogeneous':
                result['metric_matrix'] = format_array(metric_matrix)
                result['V_metric'] = format_array(matrix_to_analyze)
            
            return result
            
        except Exception as e:
            return {'success': False, 'error': str(e), 'traceback': traceback.format_exc()}


# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/calculate_afd', methods=['POST'])
def calculate_afd():
    try:
        data = request.json.get('data')
        variables = request.json.get('variables')
        observation_names = request.json.get('observation_names')
        class_labels = request.json.get('class_labels')
        
        if not data or not class_labels:
            return jsonify({'success': False, 'error': 'Données ou classes manquantes'})
        
        X = np.array(data, dtype=float)
        y = np.array(class_labels)
        
        if X.shape[0] != len(y):
            return jsonify({'success': False, 'error': 'Nombre d\'observations incohérent'})
        
        if len(np.unique(y)) < 2:
            return jsonify({'success': False, 'error': 'Au moins 2 classes sont nécessaires pour l\'AFD'})
        
        afd = AFD()
        afd.fit(X, y)
        
        X_projected = afd.transform(X)
        centroids_proj = afd.get_centroids_projected()
        diagonal_matrix = afd.get_diagonal_matrix()
        
        result = {
            'success': True,
            'variables': variables,
            'observation_names': observation_names if observation_names else [str(i+1) for i in range(X.shape[0])],
            'classes': afd.classes,
            'n_classes': len(afd.classes),
            'max_axes': afd.max_axes,
            'W': afd.W.tolist(),
            'B': afd.B.tolist(),
            'W_inv_B': afd.W_inv_B.tolist() if afd.W_inv_B is not None else None,
            'diagonal_matrix': diagonal_matrix.tolist() if diagonal_matrix is not None else None,
            'eigenvalues': afd.eigenvalues.tolist(),
            'explained_variance_ratio': afd.explained_variance_ratio.tolist(),
            'axes': afd.axes.tolist(),
            'projection_data': X_projected.tolist(),
            'projection_classes': y.tolist(),
            'centroids_proj': centroids_proj,
            'class_means': {k: v.tolist() for k, v in afd.class_means.items()},
            'global_mean': afd.global_mean.tolist()
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()})


@app.route('/export_afd', methods=['POST'])
def export_afd():
    try:
        data = request.json
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            # Matrice intra-classe W
            df_W = pd.DataFrame(data['W'], index=data['variables'], columns=data['variables'])
            df_W.to_excel(writer, sheet_name='Matrice_Intra_W')
            
            # Matrice inter-classe B
            df_B = pd.DataFrame(data['B'], index=data['variables'], columns=data['variables'])
            df_B.to_excel(writer, sheet_name='Matrice_Inter_B')
            
            # Matrice W⁻¹B
            if data.get('W_inv_B'):
                df_W_inv_B = pd.DataFrame(data['W_inv_B'], index=data['variables'], columns=data['variables'])
                df_W_inv_B.to_excel(writer, sheet_name='Matrice_WinvB')
            
            # Valeurs propres
            df_eigen = pd.DataFrame({
                'Axe': [f'Axe{i+1}' for i in range(len(data['eigenvalues']))],
                'Valeur Propre': data['eigenvalues'],
                'Pourcentage': [v * 100 for v in data['explained_variance_ratio']]
            })
            df_eigen.to_excel(writer, sheet_name='Valeurs_Propres', index=False)
            
            # Axes discriminants
            df_axes = pd.DataFrame(data['axes'], 
                                   index=data['variables'], 
                                   columns=[f'Axe{i+1}' for i in range(len(data['axes'][0]))])
            df_axes.to_excel(writer, sheet_name='Axes_Discriminants')
            
            # Projection des individus
            proj_cols = [f'Axe{i+1}' for i in range(len(data['projection_data'][0]))]
            df_proj = pd.DataFrame(data['projection_data'], 
                                   index=data['observation_names'], 
                                   columns=proj_cols)
            df_proj['Classe'] = data['projection_classes']
            df_proj.to_excel(writer, sheet_name='Projection_Individus')
            
            # Centroïdes projetés
            df_centroids = pd.DataFrame(data['centroids_proj']).T
            if len(df_centroids.columns) > 0:
                df_centroids.columns = [f'Axe{i+1}' for i in range(len(df_centroids.columns))]
            df_centroids.to_excel(writer, sheet_name='Centroides_Projetes')
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'afd_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/calculate_pca', methods=['POST'])
def calculate_pca():
    try:
        data = request.json
        X = np.array(data['data'])
        variables = data['variables']
        observation_names = data.get('observation_names')
        acp_type = data.get('acp_type', 'normee')
        data_type = data.get('data_type', 'homogeneous')
        selection_criteria = data.get('selection_criteria', 'kaiser')
        threshold = data.get('threshold', 80)
        
        if acp_type == 'normee':
            result = PCAAnalyzer.calculate_pca_normee(X, variables, observation_names, selection_criteria, threshold)
        else:
            result = PCAAnalyzer.calculate_pca_non_normee(X, variables, observation_names, data_type, threshold)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()})


@app.route('/calculate_contributions', methods=['POST'])
def calculate_contributions():
    try:
        data = request.json
        X = np.array(data['data'])
        variables = data['variables']
        observation_names = data.get('observation_names')
        data_type = data.get('data_type', 'homogeneous')
        
        mean = np.mean(X, axis=0)
        X_c = X - mean
        n = X.shape[0]
        V = (1/n) * np.dot(X_c.T, X_c)
        V = (V + V.T) / 2
        
        if data_type == 'heterogeneous':
            diag = V.diagonal()
            inv_diag = np.where(diag != 0, 1.0/diag, 0.0)
            metric_matrix = np.diag(inv_diag)
            matrix_to_analyze = np.dot(metric_matrix, V)
            matrix_to_analyze = (matrix_to_analyze + matrix_to_analyze.T) / 2
            eigenvalues, eigenvectors = np.linalg.eig(matrix_to_analyze)
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            selected_eigenvalues = eigenvalues[:min(len(eigenvalues), X.shape[1]-1)]
            selected_eigenvectors = eigenvectors[:, :len(selected_eigenvalues)]
            
            principal_components = []
            for i in range(len(selected_eigenvalues)):
                produit = np.dot(X_c, np.dot(metric_matrix, selected_eigenvectors[:, i]))
                principal_components.append(produit)
            principal_components = np.array(principal_components).T
        else:
            eigenvalues, eigenvectors = np.linalg.eig(V)
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            selected_eigenvalues = eigenvalues[:min(len(eigenvalues), X.shape[1]-1)]
            selected_eigenvectors = eigenvectors[:, :len(selected_eigenvalues)]
            principal_components = np.array([np.dot(X_c, selected_eigenvectors[:, i]) for i in range(len(selected_eigenvalues))]).T
        
        p = len(selected_eigenvalues)
        contributions = []
        for i in range(n):
            row = []
            for j in range(p):
                val = (1/n) * principal_components[i][j]**2 / selected_eigenvalues[j]
                row.append(float(val))
            contributions.append(row)
        
        cos2 = []
        for i in range(n):
            if data_type == 'homogeneous':
                d2 = np.sum(X_c[i]**2)
            else:
                d2 = np.dot(np.dot(X_c[i], metric_matrix), X_c[i])
            if d2 == 0:
                d2 = 1e-10
            row = []
            for j in range(p):
                val = principal_components[i][j]**2 / d2
                row.append(float(val))
            cos2.append(row)
        
        return jsonify({
            'success': True,
            'contributions': contributions,
            'cos2': cos2
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()})


@app.route('/check_excel_sheets', methods=['POST'])
def check_excel_sheets():
    try:
        file = request.files['file']
        if file.filename.endswith(('.xlsx', '.xls')):
            df_dict = pd.read_excel(file, sheet_name=None)
            sheets_info = []
            for name, df in df_dict.items():
                sheets_info.append({
                    'name': name,
                    'rows': len(df),
                    'cols': len(df.columns)
                })
            return jsonify({
                'success': True,
                'has_multiple_sheets': len(sheets_info) > 1,
                'sheets': sheets_info
            })
        else:
            return jsonify({
                'success': True,
                'has_multiple_sheets': False,
                'sheets': []
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/upload_excel_sheet', methods=['POST'])
def upload_excel_sheet():
    try:
        file = request.files['file']
        sheet_index = int(request.form.get('sheet_index', 0))
        analysis_method = request.form.get('analysis_method', 'acp')
        
        if file.filename.endswith(('.xlsx', '.xls')):
            df_dict = pd.read_excel(file, sheet_name=None)
            sheet_names = list(df_dict.keys())
            df = df_dict[sheet_names[sheet_index]]
        else:
            df = pd.read_csv(file)
            sheet_names = ['Data']
        
        # Convert to numeric if possible
        df = df.apply(pd.to_numeric, errors='ignore')
        
        if analysis_method == 'afd':
            # Pour AFD: 
            # Colonne 1 = Classe (Groupe)
            # Colonne 2 = Nom/Label de l'individu
            # Colonnes suivantes = Variables
            first_col = df.columns[0]
            second_col = df.columns[1] if len(df.columns) > 1 else None
            
            class_labels = df[first_col].astype(str).tolist()
            
            if second_col:
                observation_names = df[second_col].astype(str).tolist()
                variables_cols = df.columns[2:].tolist()
            else:
                observation_names = df.index.astype(str).tolist()
                variables_cols = df.columns[1:].tolist()
            
            # Garder uniquement les colonnes numériques pour les variables
            numeric_vars = []
            for col in variables_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric_vars.append(col)
            
            variables = numeric_vars
            data = df[variables].values.tolist() if variables else []
            
            return jsonify({
                'success': True,
                'data': data,
                'variables': variables,
                'observation_names': observation_names,
                'class_labels': class_labels,
                'sheet_name': sheet_names[sheet_index] if sheet_names else 'Data'
            })
        else:
            # Pour ACP: première colonne = noms des individus
            first_col = df.columns[0]
            observation_names = df[first_col].astype(str).tolist()
            variables_cols = df.columns[1:].tolist()
            
            numeric_vars = []
            for col in variables_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric_vars.append(col)
            
            variables = numeric_vars
            data = df[variables].values.tolist() if variables else []
            
            return jsonify({
                'success': True,
                'data': data,
                'variables': variables,
                'observation_names': observation_names,
                'sheet_name': sheet_names[sheet_index] if sheet_names else 'Data'
            })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/export_all_matrices', methods=['POST'])
def export_all_matrices():
    try:
        data = request.json
        pca_result = data['pca_result']
        acp_type = data['acp_type']
        data_type = data.get('data_type', 'homogeneous')
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df_original = pd.DataFrame(pca_result['original_data'], 
                                        index=pca_result['observation_names'], 
                                        columns=pca_result['variables'])
            df_original.to_excel(writer, sheet_name='Donnees_Originales')
            
            if acp_type == 'normee':
                df_Z = pd.DataFrame(pca_result['Z'], 
                                     index=pca_result['observation_names'], 
                                     columns=pca_result['variables'])
                df_Z.to_excel(writer, sheet_name='Matrice_Z_Standardisee')
                
                df_R = pd.DataFrame(pca_result['R'], 
                                     index=pca_result['variables'], 
                                     columns=pca_result['variables'])
                df_R.to_excel(writer, sheet_name='Matrice_Correlation_R')
            else:
                df_Xc = pd.DataFrame(pca_result['X_c'], 
                                      index=pca_result['observation_names'], 
                                      columns=pca_result['variables'])
                df_Xc.to_excel(writer, sheet_name='Matrice_Xc_Centree')
                
                if data_type == 'heterogeneous':
                    df_metric = pd.DataFrame(pca_result['metric_matrix'], 
                                              index=pca_result['variables'], 
                                              columns=pca_result['variables'])
                    df_metric.to_excel(writer, sheet_name='Matrice_Metrique_M')
                    
                    df_V_metric = pd.DataFrame(pca_result['V_metric'], 
                                                index=pca_result['variables'], 
                                                columns=pca_result['variables'])
                    df_V_metric.to_excel(writer, sheet_name='Matrice_V_M')
                else:
                    df_V = pd.DataFrame(pca_result['V'], 
                                         index=pca_result['variables'], 
                                         columns=pca_result['variables'])
                    df_V.to_excel(writer, sheet_name='Matrice_Variance_V')
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'pca_matrices_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/export_matrices', methods=['POST'])
def export_matrices():
    try:
        data = request.json
        pca_result = data['pca_result']
        acp_type = data['acp_type']
        data_type = data.get('data_type', 'homogeneous')
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            if acp_type == 'normee':
                df_R = pd.DataFrame(pca_result['R'], 
                                     index=pca_result['variables'], 
                                     columns=pca_result['variables'])
                df_R.to_excel(writer, sheet_name='Matrice_Correlation_R')
            else:
                if data_type == 'heterogeneous':
                    df_metric = pd.DataFrame(pca_result['metric_matrix'], 
                                              index=pca_result['variables'], 
                                              columns=pca_result['variables'])
                    df_metric.to_excel(writer, sheet_name='Matrice_Metrique_M')
                    
                    df_V_metric = pd.DataFrame(pca_result['V_metric'], 
                                                index=pca_result['variables'], 
                                                columns=pca_result['variables'])
                    df_V_metric.to_excel(writer, sheet_name='Matrice_V_M')
                else:
                    df_V = pd.DataFrame(pca_result['V'], 
                                         index=pca_result['variables'], 
                                         columns=pca_result['variables'])
                    df_V.to_excel(writer, sheet_name='Matrice_Variance_V')
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'matrices_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/export_eigen', methods=['POST'])
def export_eigen():
    try:
        data = request.json
        pca_result = data['pca_result']
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df_eigen = pd.DataFrame({
                'Rang': range(1, len(pca_result['eigenvalues']) + 1),
                'Valeur_Propre': pca_result['eigenvalues'],
                'Pourcentage_Variance': [v / sum(pca_result['eigenvalues']) * 100 for v in pca_result['eigenvalues']],
                'Cumul_Pourcentage': [sum(pca_result['eigenvalues'][:i+1]) / sum(pca_result['eigenvalues']) * 100 for i in range(len(pca_result['eigenvalues']))],
                'Retenue': [i in pca_result['selected_indices'] for i in range(len(pca_result['eigenvalues']))]
            })
            df_eigen.to_excel(writer, sheet_name='Valeurs_Propres', index=False)
            
            df_vectors = pd.DataFrame(pca_result['eigenvectors'], 
                                       index=pca_result['variables'], 
                                       columns=[f'Vecteur_{i+1}' for i in range(len(pca_result['eigenvalues']))])
            df_vectors.to_excel(writer, sheet_name='Vecteurs_Propres')
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'eigen_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/export_components', methods=['POST'])
def export_components():
    try:
        data = request.json
        pca_result = data['pca_result']
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            components_cols = [f'CP{i+1}' for i in range(len(pca_result['principal_components'][0]))]
            df_components = pd.DataFrame(pca_result['principal_components'], 
                                          index=pca_result['observation_names'], 
                                          columns=components_cols)
            df_components.to_excel(writer, sheet_name='Composantes_Principales')
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'components_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/export_contributions', methods=['POST'])
def export_contributions():
    try:
        data = request.json
        pca_result = data['pca_result']
        method = data.get('contribution_method', 'relative')
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            if method == 'relative':
                contributions = pca_result.get('contributions', [])
                title = 'Contributions_Relatives_CTR'
            else:
                contributions = pca_result.get('cos2', [])
                title = 'COS2_Qualite'
            
            if contributions:
                components_cols = [f'CP{i+1}' for i in range(len(contributions[0]))]
                df_contrib = pd.DataFrame(contributions, 
                                           index=pca_result['observation_names'], 
                                           columns=components_cols)
                df_contrib.to_excel(writer, sheet_name=title)
        
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f'contributions_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 80)
    print("DASHBOARD ANALYSE FACTORIELLE - Version avec ACP et AFD")
    print("=" * 80)
    print("\n✓ Interface 3D originale conservée")
    print("✓ ACP Normée & ACP Non Normée")
    print("\n✓ Format des fichiers:")
    print("    - ACP: Première colonne = Noms des individus")
    print("    - AFD: Colonne 1 = CLASSE, Colonne 2 = NOM, Colonnes suivantes = VARIABLES")
    print("\n✓ AFD menu séparé avec sous-sections")
    print("✓ Graphique AFD avec couleurs personnalisées")
    print("✓ Bouton Importer après sélection du fichier")
    print("=" * 80)
    app.run(debug=True, host='0.0.0.0', port=5000)