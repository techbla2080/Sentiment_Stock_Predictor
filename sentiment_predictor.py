import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# NLP Libraries
import nltk
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_auc_score, roc_curve

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

class SentimentStockPredictor:
    """
    Sentiment-Based Stock Price Direction Predictor
    Combines NLP sentiment analysis with technical indicators and ML
    """
    
    def __init__(self, ticker: str, start_date: str = None, end_date: str = None):
        """
        Initialize predictor
        
        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        """
        self.ticker = ticker
        self.start_date = start_date or (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        
        # Initialize sentiment analyzers
        self.sia = SentimentIntensityAnalyzer()
        
        # Data storage
        self.price_data = None
        self.features_df = None
        self.model = None
        self.scaler = StandardScaler()
        
        print(f"Initialized Sentiment Predictor for {ticker}")
        print(f"Date range: {self.start_date} to {self.end_date}")
    
    def fetch_stock_data(self) -> pd.DataFrame:
        """Fetch historical stock price data"""
        print(f"\nFetching stock data for {self.ticker}...")
        
        try:
            stock = yf.Ticker(self.ticker)
            self.price_data = stock.history(start=self.start_date, end=self.end_date)
            
            if self.price_data.empty:
                raise ValueError(f"No data found for {self.ticker}")
            
            print(f"Downloaded {len(self.price_data)} days of price data")
            return self.price_data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def generate_sample_news(self) -> pd.DataFrame:
        """
        Generate sample news sentiment data
        In production, this would connect to News API, Twitter API, etc.
        """
        print("\nGenerating sample news sentiment data...")
        
        # Create date range matching price data
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        # Sample headlines with varying sentiment
        positive_headlines = [
            "Company reports record earnings beating expectations",
            "Stock soars on strong quarterly results",
            "Analysts upgrade rating citing strong fundamentals",
            "New product launch exceeds market expectations",
            "CEO announces major expansion plans"
        ]
        
        negative_headlines = [
            "Stock tumbles amid regulatory concerns",
            "Company misses earnings expectations",
            "Analysts downgrade on weak guidance",
            "Supply chain issues impact profitability",
            "CEO departure raises questions"
        ]
        
        neutral_headlines = [
            "Company announces quarterly results",
            "Stock trades sideways on mixed signals",
            "Analysts maintain hold rating",
            "Market watches for upcoming earnings",
            "Trading volume remains steady"
        ]
        
        # Generate sentiment data
        news_data = []
        np.random.seed(42)
        
        for date in dates:
            # Randomly select headline type
            sentiment_type = np.random.choice(['positive', 'negative', 'neutral'], 
                                            p=[0.35, 0.30, 0.35])
            
            if sentiment_type == 'positive':
                headline = np.random.choice(positive_headlines)
            elif sentiment_type == 'negative':
                headline = np.random.choice(negative_headlines)
            else:
                headline = np.random.choice(neutral_headlines)
            
            news_data.append({
                'date': date,
                'headline': headline,
                'sentiment_type': sentiment_type
            })
        
        news_df = pd.DataFrame(news_data)
        print(f"Generated {len(news_df)} news items")
        
        return news_df
    
    def analyze_sentiment(self, text: str) -> dict:
        """
        Analyze sentiment of text using multiple methods
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        # VADER sentiment (good for social media)
        vader_scores = self.sia.polarity_scores(text)
        
        # TextBlob sentiment
        blob = TextBlob(text)
        textblob_polarity = blob.sentiment.polarity
        textblob_subjectivity = blob.sentiment.subjectivity
        
        return {
            'vader_compound': vader_scores['compound'],
            'vader_positive': vader_scores['pos'],
            'vader_negative': vader_scores['neg'],
            'vader_neutral': vader_scores['neu'],
            'textblob_polarity': textblob_polarity,
            'textblob_subjectivity': textblob_subjectivity
        }
    
    def create_technical_features(self) -> pd.DataFrame:
        """Create technical indicators as features"""
        df = self.price_data.copy()
        
        # Price-based features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Moving averages
        df['sma_5'] = df['Close'].rolling(window=5).mean()
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        df['sma_50'] = df['Close'].rolling(window=50).mean()
        
        # Moving average crossovers
        df['sma_5_20_cross'] = (df['sma_5'] > df['sma_20']).astype(int)
        df['sma_20_50_cross'] = (df['sma_20'] > df['sma_50']).astype(int)
        
        # Relative Strength Index (RSI)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Volatility
        df['volatility'] = df['returns'].rolling(window=20).std()
        
        # Volume features
        df['volume_sma'] = df['Volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_diff'] = df['macd'] - df['macd_signal']
        
        return df
    
    def create_target_variable(self, df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        """
        Create target variable (1 = price up, 0 = price down)
        
        Args:
            df: DataFrame with price data
            horizon: Days ahead to predict
            
        Returns:
            DataFrame with target variable
        """
        df['future_return'] = df['Close'].shift(-horizon) / df['Close'] - 1
        df['target'] = (df['future_return'] > 0).astype(int)
        
        return df
    
    def prepare_features(self, news_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Prepare complete feature set combining technical and sentiment
        
        Args:
            news_df: DataFrame with news and sentiment
            
        Returns:
            Complete feature DataFrame
        """
        print("\nPreparing features...")
        
        # Get technical features
        tech_df = self.create_technical_features()
        
        # Add target variable
        tech_df = self.create_target_variable(tech_df, horizon=1)
        
        # If news data provided, add sentiment features
        if news_df is not None:
            # Analyze sentiment for each headline
            sentiment_scores = []
            for headline in news_df['headline']:
                scores = self.analyze_sentiment(headline)
                sentiment_scores.append(scores)
            
            sentiment_df = pd.DataFrame(sentiment_scores)
            news_df = pd.concat([news_df.reset_index(drop=True), sentiment_df], axis=1)
            
            # Aggregate daily sentiment
            news_df['date'] = pd.to_datetime(news_df['date']).dt.date
            daily_sentiment = news_df.groupby('date').agg({
                'vader_compound': 'mean',
                'vader_positive': 'mean',
                'vader_negative': 'mean',
                'textblob_polarity': 'mean',
                'textblob_subjectivity': 'mean'
            }).reset_index()
            
            # Merge with technical features
            tech_df['date'] = tech_df.index.date
            tech_df = tech_df.merge(daily_sentiment, on='date', how='left')
            tech_df = tech_df.set_index(tech_df.index)
            tech_df = tech_df.drop('date', axis=1)
            
            # Forward fill sentiment for days without news
            sentiment_cols = ['vader_compound', 'vader_positive', 'vader_negative', 
                            'textblob_polarity', 'textblob_subjectivity']
            tech_df[sentiment_cols] = tech_df[sentiment_cols].fillna(method='ffill')
            tech_df[sentiment_cols] = tech_df[sentiment_cols].fillna(0)
        
        # Drop NaN values
        tech_df = tech_df.dropna()
        
        self.features_df = tech_df
        
        print(f"Created {tech_df.shape[0]} samples with {tech_df.shape[1]} features")
        print(f"Target distribution: {tech_df['target'].value_counts().to_dict()}")
        
        return tech_df
    
    def train_model(self, model_type: str = 'logistic') -> dict:
        """
        Train machine learning model
        
        Args:
            model_type: 'logistic', 'random_forest', or 'gradient_boosting'
            
        Returns:
            Dictionary with model performance metrics
        """
        print(f"\nTraining {model_type} model...")
        
        # Select features (exclude target and non-feature columns)
        feature_cols = [col for col in self.features_df.columns 
                       if col not in ['target', 'future_return', 'Open', 'High', 'Low', 'Close', 'Volume']]
        
        X = self.features_df[feature_cols]
        y = self.features_df['target']
        
        # Split data (time series - don't shuffle)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Select and train model
        if model_type == 'logistic':
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Probabilities for ROC
        y_train_proba = self.model.predict_proba(X_train_scaled)[:, 1]
        y_test_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        results = {
            'model_type': model_type,
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'test_accuracy': accuracy_score(y_test, y_test_pred),
            'train_auc': roc_auc_score(y_train, y_train_proba),
            'test_auc': roc_auc_score(y_test, y_test_proba),
            'X_test': X_test,
            'y_test': y_test,
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba,
            'feature_names': feature_cols
        }
        
        # Print results
        print(f"\n{'='*60}")
        print(f"Model Performance - {model_type.upper()}")
        print(f"{'='*60}")
        print(f"Training Accuracy: {results['train_accuracy']:.4f}")
        print(f"Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"Training AUC-ROC: {results['train_auc']:.4f}")
        print(f"Test AUC-ROC: {results['test_auc']:.4f}")
        print(f"\nClassification Report (Test Set):")
        print(classification_report(y_test, y_test_pred, target_names=['Down', 'Up']))
        
        return results
    
    def plot_feature_importance(self, results: dict):
        """Plot feature importance for tree-based models"""
        if not hasattr(self.model, 'feature_importances_'):
            print("Feature importance not available for this model type")
            return
        
        importances = self.model.feature_importances_
        feature_names = results['feature_names']
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:20]  # Top 20
        
        plt.figure(figsize=(12, 8))
        plt.title('Top 20 Feature Importances', fontsize=16, fontweight='bold')
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Importance', fontsize=12)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, results: dict):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['y_test'], results['y_test_pred'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Down', 'Up'],
                   yticklabels=['Down', 'Up'])
        plt.title(f'Confusion Matrix - {results["model_type"].upper()}', 
                 fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, results: dict):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(results['y_test'], results['y_test_proba'])
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, linewidth=2, 
                label=f'ROC Curve (AUC = {results["test_auc"]:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {results["model_type"].upper()}', 
                 fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def backtest_strategy(self, results: dict) -> pd.DataFrame:
        """
        Backtest trading strategy based on predictions
        
        Args:
            results: Model results dictionary
            
        Returns:
            DataFrame with backtest results
        """
        print("\nBacktesting trading strategy...")
        
        # Get test period data
        test_dates = results['X_test'].index
        test_prices = self.price_data.loc[test_dates, 'Close']
        
        # Create backtest DataFrame
        backtest_df = pd.DataFrame({
            'date': test_dates,
            'price': test_prices.values,
            'actual_direction': results['y_test'].values,
            'predicted_direction': results['y_test_pred'],
            'prediction_proba': results['y_test_proba']
        })
        
        # Calculate returns
        backtest_df['actual_return'] = backtest_df['price'].pct_change()
        
        # Strategy: Go long if predict up, stay out if predict down
        backtest_df['strategy_return'] = np.where(
            backtest_df['predicted_direction'] == 1,
            backtest_df['actual_return'],
            0
        )
        
        # Buy and hold benchmark
        backtest_df['buy_hold_return'] = backtest_df['actual_return']
        
        # Cumulative returns
        backtest_df['strategy_cumulative'] = (1 + backtest_df['strategy_return']).cumprod()
        backtest_df['buy_hold_cumulative'] = (1 + backtest_df['buy_hold_return']).cumprod()
        
        # Calculate metrics
        strategy_total_return = backtest_df['strategy_cumulative'].iloc[-1] - 1
        buy_hold_total_return = backtest_df['buy_hold_cumulative'].iloc[-1] - 1
        
        strategy_sharpe = backtest_df['strategy_return'].mean() / backtest_df['strategy_return'].std() * np.sqrt(252)
        buy_hold_sharpe = backtest_df['buy_hold_return'].mean() / backtest_df['buy_hold_return'].std() * np.sqrt(252)
        
        print(f"\n{'='*60}")
        print("Backtest Results")
        print(f"{'='*60}")
        print(f"Period: {test_dates[0].date()} to {test_dates[-1].date()}")
        print(f"Trading Days: {len(backtest_df)}")
        print(f"\nStrategy Total Return: {strategy_total_return:.2%}")
        print(f"Buy & Hold Total Return: {buy_hold_total_return:.2%}")
        print(f"Outperformance: {(strategy_total_return - buy_hold_total_return):.2%}")
        print(f"\nStrategy Sharpe Ratio: {strategy_sharpe:.3f}")
        print(f"Buy & Hold Sharpe Ratio: {buy_hold_sharpe:.3f}")
        
        # Correct predictions
        correct_predictions = (backtest_df['actual_direction'] == backtest_df['predicted_direction']).sum()
        accuracy = correct_predictions / len(backtest_df)
        print(f"\nPrediction Accuracy: {accuracy:.2%}")
        
        return backtest_df
    
    def plot_backtest_results(self, backtest_df: pd.DataFrame):
        """Plot backtest performance"""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Cumulative returns
        axes[0].plot(backtest_df['date'], backtest_df['strategy_cumulative'], 
                    linewidth=2, label='ML Strategy')
        axes[0].plot(backtest_df['date'], backtest_df['buy_hold_cumulative'], 
                    linewidth=2, label='Buy & Hold', alpha=0.7)
        axes[0].set_ylabel('Cumulative Return', fontsize=12)
        axes[0].set_title('Strategy Performance Comparison', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # Stock price with predictions
        axes[1].plot(backtest_df['date'], backtest_df['price'], 
                    linewidth=1.5, color='black', alpha=0.7, label='Stock Price')
        
        # Mark correct and incorrect predictions
        correct = backtest_df[backtest_df['actual_direction'] == backtest_df['predicted_direction']]
        incorrect = backtest_df[backtest_df['actual_direction'] != backtest_df['predicted_direction']]
        
        axes[1].scatter(correct['date'], correct['price'], 
                       color='green', marker='^', s=30, alpha=0.6, label='Correct Prediction')
        axes[1].scatter(incorrect['date'], incorrect['price'], 
                       color='red', marker='v', s=30, alpha=0.6, label='Incorrect Prediction')
        
        axes[1].set_xlabel('Date', fontsize=12)
        axes[1].set_ylabel('Stock Price ($)', fontsize=12)
        axes[1].set_title('Predictions vs Actual Price Movement', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# Example Usage
if __name__ == "__main__":
    print("="*70)
    print("SENTIMENT-BASED STOCK PREDICTOR")
    print("Combining NLP + Machine Learning for Stock Direction Prediction")
    print("="*70)
    
    # Initialize predictor
    ticker = "AAPL"
    predictor = SentimentStockPredictor(
        ticker=ticker,
        start_date=(datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d'),
        end_date=datetime.now().strftime('%Y-%m-%d')
    )
    
    # Fetch stock data
    predictor.fetch_stock_data()
    
    # Generate sample news (in production, use real news API)
    news_df = predictor.generate_sample_news()
    
    # Prepare features
    features_df = predictor.prepare_features(news_df)
    
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)
    
    # Train Logistic Regression
    print("\n1. LOGISTIC REGRESSION")
    lr_results = predictor.train_model('logistic')
    
    # Train Random Forest
    print("\n2. RANDOM FOREST")
    rf_results = predictor.train_model('random_forest')
    
    # Train Gradient Boosting
    print("\n3. GRADIENT BOOSTING")
    gb_results = predictor.train_model('gradient_boosting')
    
    # Use best model for analysis (Gradient Boosting typically best)
    best_results = gb_results
    
    print("\n" + "="*70)
    print("VISUALIZATIONS & ANALYSIS")
    print("="*70)
    
    # Plot feature importance
    predictor.plot_feature_importance(best_results)
    
    # Plot confusion matrix
    predictor.plot_confusion_matrix(best_results)
    
    # Plot ROC curve
    predictor.plot_roc_curve(best_results)
    
    # Backtest strategy
    backtest_df = predictor.backtest_strategy(best_results)
    
    # Plot backtest results
    predictor.plot_backtest_results(backtest_df)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nKey Takeaways:")
    print("• Sentiment analysis combined with technical indicators")
    print("• Multiple ML models compared (Logistic, RF, GB)")
    print("• Backtested trading strategy vs buy-and-hold")
    print("• Feature importance reveals key predictive factors")
    print("\nNext Steps:")
    print("• Integrate real news API (NewsAPI, Alpha Vantage)")
    print("• Add social media sentiment (Twitter, Reddit)")
    print("• Implement real-time prediction pipeline")
    print("• Add more technical indicators and sentiment sources")