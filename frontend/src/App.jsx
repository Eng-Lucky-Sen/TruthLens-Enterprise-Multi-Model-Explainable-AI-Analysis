import { useState, useRef } from 'react';
import axios from 'axios';
import { Search, Mic, Activity, Layers, Cpu, Zap } from 'lucide-react';
import './index.css';

function App() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [isRecording, setIsRecording] = useState(false);

  // Web Speech API setup
  const recognitionRef = useRef(null);

  const startVoiceInput = () => {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      alert("Your browser doesn't support Voice Input. Try Chrome or Edge.");
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognitionRef.current = new SpeechRecognition();
    recognitionRef.current.continuous = true;
    recognitionRef.current.interimResults = true;

    recognitionRef.current.onstart = () => setIsRecording(true);
    
    recognitionRef.current.onresult = (event) => {
      let currentTranscript = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        currentTranscript += event.results[i][0].transcript;
      }
      setText(prev => prev ? prev + " " + currentTranscript : currentTranscript);
    };

    recognitionRef.current.onerror = (event) => {
      console.error("Speech recognition error", event.error);
      setIsRecording(false);
    };

    recognitionRef.current.onend = () => setIsRecording(false);
    
    recognitionRef.current.start();
  };

  const stopVoiceInput = () => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      setIsRecording(false);
    }
  };

  const toggleRecording = () => {
    if (isRecording) {
      stopVoiceInput();
    } else {
      startVoiceInput();
    }
  };

  const analyzeNews = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyze.');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await axios.post('http://localhost:8000/predict', { text });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.detail || 'Failed to connect to the backend. Is it running?');
    } finally {
      setLoading(false);
    }
  };

  // Helper to render metrics
  const renderMetrics = (metrics) => (
    <div className="metrics-grid">
      <div className="metric-box">
        <span className="metric-value">{(metrics.accuracy * 100).toFixed(1)}%</span>
        <span className="metric-label">Accuracy</span>
      </div>
      <div className="metric-box">
        <span className="metric-value">{(metrics.precision * 100).toFixed(1)}%</span>
        <span className="metric-label">Precision</span>
      </div>
      <div className="metric-box">
        <span className="metric-value">{(metrics.recall * 100).toFixed(1)}%</span>
        <span className="metric-label">Recall</span>
      </div>
      <div className="metric-box">
        <span className="metric-value">{(metrics.f1_score * 100).toFixed(1)}%</span>
        <span className="metric-label">F1 Score</span>
      </div>
    </div>
  );

  return (
    <div className="glass-panel">
      <h1>TruthLens Enterprise</h1>
      <p className="subtitle">Multi-Model Explainable AI Analysis</p>

      <div className="input-section">
        <div className="textarea-wrapper">
          <textarea
            placeholder="Paste text or click the mic to speak..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>
        
        <div className="controls-row">
          <button 
            className={`btn-voice ${isRecording ? 'recording' : ''}`}
            onClick={toggleRecording}
            title={isRecording ? "Stop Recording" : "Start Voice Input"}
          >
            <Mic size={24} />
          </button>
          
          <button 
            className="btn-primary" 
            onClick={analyzeNews} 
            disabled={loading || (!text.trim() && !isRecording)}
          >
            {loading ? (
              <><div className="spinner"></div> Running Deep Analysis...</>
            ) : (
              <><Zap size={20} /> Analyze Intelligence</>
            )}
          </button>
        </div>
      </div>

      {error && <div className="error-message" style={{color: '#ff3366', padding: '1rem', background: 'rgba(255,51,102,0.1)', borderRadius: '12px'}}>{error}</div>}

      {result && (
        <div className="dashboard-grid">
          
          {/* DistilBERT Card */}
          <div className="model-card">
            <div className="card-header">
              <h2 className="model-name"><Cpu size={24} color="#00f0ff" /> DistilBERT Model</h2>
              <div className={result.distilbert.prediction === 'Fake' ? 'badge-fake' : 'badge-real'}>
                {result.distilbert.prediction} ({(result.distilbert.confidence * 100).toFixed(1)}%)
              </div>
            </div>
            
            {renderMetrics(result.metrics.distilbert)}

            {/* Explainable AI Highlight */}
            <div className="lime-section">
              <h3 className="lime-title"><Layers size={18} /> Explainable AI (LIME) Contributors:</h3>
              <div className="lime-tags">
                {result.lime_highlights.length > 0 ? (
                  result.lime_highlights.map((item, idx) => (
                    <span 
                      key={idx} 
                      className={`lime-tag ${item.weight > 0 ? 'tag-real' : 'tag-fake'}`}
                      title={`Weight: ${item.weight.toFixed(4)}`}
                    >
                      {item.word} {item.weight > 0 ? '↑' : '↓'}
                    </span>
                  ))
                ) : (
                  <span style={{color: '#8b92a5', fontSize: '0.9rem'}}>No significant keywords extracted for this text.</span>
                )}
              </div>
            </div>
          </div>

          {/* Baseline TF-IDF Card */}
          <div className="model-card">
            <div className="card-header">
              <h2 className="model-name"><Activity size={24} color="#ff007f" /> TF-IDF + LogReg</h2>
              <div className={result.logreg.prediction === 'Fake' ? 'badge-fake' : 'badge-real'}>
                {result.logreg.prediction} ({(result.logreg.confidence * 100).toFixed(1)}%)
              </div>
            </div>
            
            {renderMetrics(result.metrics.logreg)}

            <div className="lime-section">
              <h3 className="lime-title" style={{color: '#8b92a5'}}>Baseline Context:</h3>
              <p style={{fontSize: '0.9rem', color: '#8b92a5', margin: 0, lineHeight: 1.5}}>
                This is a traditional Machine Learning baseline model trained locally on TF-IDF features. 
                It generally struggles with complex semantic understanding compared to the Transformer model on the left, but provides a solid statistical baseline comparison.
              </p>
            </div>
          </div>

        </div>
      )}
    </div>
  );
}

export default App;
