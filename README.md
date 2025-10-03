# Sentiment-Based Stock Price Predictor

AI-powered stock direction prediction combining Natural Language Processing (NLP) sentiment analysis with technical indicators and machine learning.

![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Overview

Predicts next-day stock price direction by combining sentiment analysis from news headlines with technical indicators using machine learning. Designed for AI-driven funds, fintech startups, and quantitative researchers.

## Features

### NLP Sentiment Analysis
- **VADER Sentiment** - Optimized for social media and news
- **TextBlob** - Polarity and subjectivity scoring
- **Daily aggregation** - Multiple news sources per day
- **Real-time ready** - Framework for live feeds

### Technical Indicators
- **Moving Averages** - SMA 5/20/50 with crossovers
- **RSI** - Relative Strength Index
- **Bollinger Bands** - Volatility bands
- **MACD** - Trend momentum
- **Volume Analysis** - Volume ratios
- **Volatility** - Rolling standard deviation

### Machine Learning
- **Logistic Regression** - Fast baseline
- **Random Forest** - Ensemble method
- **Gradient Boosting** - Advanced performance

### Backtesting
- Strategy simulation (long-only)
- Sharpe ratio calculation
- Buy-and-hold comparison
- Visual analytics

## Installation
```bash