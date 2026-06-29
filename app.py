import os
import pandas as pd
import nltk
from flask import Flask, render_template, request, jsonify, send_file
from nltk.sentiment import SentimentIntensityAnalyzer
from io import BytesIO
import uuid
import tempfile

app = Flask(__name__)

# Ensure VADER lexicon is downloaded
nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

# Temporary storage for generated CSV files
TEMP_DIR = tempfile.gettempdir()


def classify_sentiment(compound_score):
    """Categorize sentiment based on compound score."""
    if compound_score >= 0.05:
        return 'Positive'
    elif compound_score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """Analyze a single text and return sentiment details."""
    data = request.get_json()
    text = data.get('text', '')
    if not text.strip():
        return jsonify({'error': 'No text provided'}), 400

    scores = sia.polarity_scores(text)
    sentiment = classify_sentiment(scores['compound'])
    return jsonify({
        'text': text,
        'compound': scores['compound'],
        'positive': scores['pos'],
        'neutral': scores['neu'],
        'negative': scores['neg'],
        'sentiment': sentiment
    })


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    """Process uploaded CSV, add sentiment columns, return stats and file."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # --- Encoding fallback starts here ---
    # Read the raw bytes once
    file_bytes = file.read()
    encodings_to_try = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None
    last_error = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding=enc)
            break  # success, exit loop
        except Exception as e:
            last_error = e
            continue

    if df is None:
        return jsonify({
            'error': (f'Could not read CSV with any common encoding. '
                      f'Last error: {str(last_error)}. '
                      f'Please save your file as UTF-8 and try again.')
        }), 400
    # --- Encoding fallback ends ---

    # Detect the column containing text (first column that looks like text)
    text_column = None
    for col in df.columns:
        if df[col].dtype == object and df[col].str.len().mean() > 10:  # heuristic
            text_column = col
            break
    if text_column is None:
        # fallback: use first column
        text_column = df.columns[0]

    # Apply sentiment analysis
    df['sentiment_compound'] = df[text_column].astype(str).apply(
        lambda x: sia.polarity_scores(x)['compound'])
    df['sentiment'] = df['sentiment_compound'].apply(classify_sentiment)

    # Count sentiments
    sentiment_counts = df['sentiment'].value_counts().to_dict()
    total = len(df)
    stats = {
        'total': total,
        'positive': sentiment_counts.get('Positive', 0),
        'neutral': sentiment_counts.get('Neutral', 0),
        'negative': sentiment_counts.get('Negative', 0),
        'percent_positive': round((sentiment_counts.get('Positive', 0) / total) * 100, 1),
        'percent_neutral': round((sentiment_counts.get('Neutral', 0) / total) * 100, 1),
        'percent_negative': round((sentiment_counts.get('Negative', 0) / total) * 100, 1),
    }

    # Save processed file temporarily
    output_filename = f"sentiment_analysis_{uuid.uuid4().hex}.csv"
    output_path = os.path.join(TEMP_DIR, output_filename)
    df.to_csv(output_path, index=False)

    # Return statistics and a download link
    return jsonify({
        'stats': stats,
        'download_url': f'/download/{output_filename}',
        'message': 'CSV processed successfully'
    })


@app.route('/download/<filename>')
def download_file(filename):
    """Serve the processed CSV file."""
    file_path = os.path.join(TEMP_DIR, filename)
    if not os.path.exists(file_path):
        return "File not found", 404
    return send_file(file_path, as_attachment=True, download_name=filename)


if __name__ == '__main__':
    app.run(debug=True, port=5000)