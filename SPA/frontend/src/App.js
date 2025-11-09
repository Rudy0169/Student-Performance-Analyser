import React, { useState, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  BarChart, Bar, ResponsiveContainer, PieChart, Pie, Cell
} from 'recharts';
import './App.css';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884D8'];

function App() {
  const [activeTab, setActiveTab] = useState('upload');
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [uploadedData, setUploadedData] = useState(null);
  const [modelResults, setModelResults] = useState([]);
  const [isTraining, setIsTraining] = useState(false);
  const [predictionFeatures, setPredictionFeatures] = useState({});
  const [predictionResult, setPredictionResult] = useState(null);
  const [featureImportance, setFeatureImportance] = useState({});
  const [predictions, setPredictions] = useState([]);

  useEffect(() => {
    fetchDatasets();
  }, []);

  const fetchDatasets = async () => {
    try {
      const response = await fetch(`${API}/datasets`);
      const data = await response.json();
      setDatasets(data);
    } catch (error) {
      console.error('Error fetching datasets:', error);
    }
  };

  const onDrop = async (acceptedFiles) => {
    const file = acceptedFiles[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API}/upload-dataset`, {
        method: 'POST',
        body: formData,
      });

      const result = await response.json();
      if (result.success) {
        setUploadedData(result);
        fetchDatasets();
        setActiveTab('datasets');
      } else {
        console.error('Error uploading dataset');
      }
    } catch (error) {
      console.error('Error uploading file:', error);
      console.error('Error uploading file');
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'text/csv': ['.csv']
    },
    multiple: false
  });

  const trainModels = async (datasetId, targetColumn) => {
    setIsTraining(true);
    try {
      const response = await fetch(`${API}/train-models/${datasetId}?target_column=${targetColumn}`, {
        method: 'POST',
      });

      const result = await response.json();
      if (result.success) {
        console.log(`Models trained successfully! Best model: ${result.best_model} (R2 = ${result.best_r2_score.toFixed(3)})`);
        fetchModelResults(datasetId);
        fetchFeatureImportance(datasetId);
      } else {
        console.error('Error training models');
      }
    } catch (error) {
      console.error('Error training models:', error);
      console.error('Error training models');
    } finally {
      setIsTraining(false);
    }
  };

  const fetchModelResults = async (datasetId) => {
    try {
      const response = await fetch(`${API}/model-results/${datasetId}`);
      const results = await response.json();
      setModelResults(results);
    } catch (error) {
      console.error('Error fetching model results:', error);
    }
  };

  const fetchFeatureImportance = async (datasetId) => {
    try {
      const response = await fetch(`${API}/feature-importance/${datasetId}`);
      const result = await response.json();
      if (result.success) {
        setFeatureImportance(result.feature_importance);
      }
    } catch (error) {
      console.error('Error fetching feature importance:', error);
    }
  };

  const makePrediction = async () => {
    if (!selectedDataset) return;

    try {
      const response = await fetch(`${API}/predict/${selectedDataset.id}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          dataset_id: selectedDataset.id,
          features: predictionFeatures
        }),
      });

      const result = await response.json();
      if (result.success) {
        setPredictionResult(result);
        fetchPredictions(selectedDataset.id);
      } else {
        console.error('Error making prediction');
      }
    } catch (error) {
      console.error('Error making prediction:', error);
      console.error('Error making prediction');
    }
  };

  const fetchPredictions = async (datasetId) => {
    try {
      const response = await fetch(`${API}/predictions/${datasetId}`);
      const data = await response.json();
      setPredictions(data);
    } catch (error) {
      console.error('Error fetching predictions:', error);
    }
  };

  const handleFeatureChange = (feature, value) => {
    setPredictionFeatures(prev => ({
      ...prev,
      [feature]: value
    }));
  };

  const renderUploadSection = () => (
    <div className="bg-white rounded-lg shadow-lg p-8">
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Upload Student Performance Dataset</h2>
      
      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors ${
          isDragActive
            ? 'border-blue-500 bg-blue-50'
            : 'border-gray-300 hover:border-blue-400 hover:bg-gray-50'
        }`}
      >
        <input {...getInputProps()} />
        <div className="space-y-4">
          <svg className="mx-auto h-16 w-16 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 48 48">
            <path d="M28 8H12a4 4 0 00-4 4v20m32-12v8m0 0v8a4 4 0 01-4 4H12a4 4 0 01-4-4v-4m32-4l-3.172-3.172a4 4 0 00-5.656 0L28 28M8 32l9.172-9.172a4 4 0 015.656 0L28 28m0 0l4 4m4-24h8m-4-4v8m-12 4h.02" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div>
            <p className="text-xl text-gray-600">
              {isDragActive ? "Drop the CSV file here..." : "Drag & drop a CSV file here, or click to select"}
            </p>
            <p className="text-sm text-gray-500 mt-2">Supports student performance datasets with academic and behavioral features</p>
          </div>
        </div>
      </div>

      {uploadedData && (
        <div className="mt-8 p-6 bg-green-50 rounded-lg">
          <h3 className="text-lg font-semibold text-green-800 mb-4">Dataset Uploaded Successfully!</h3>
          <div className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <span className="font-medium">Rows:</span> {uploadedData.dataset.shape.rows}
            </div>
            <div>
              <span className="font-medium">Columns:</span> {uploadedData.dataset.shape.columns}
            </div>
            <div className="col-span-2">
              <span className="font-medium">Suggested Target:</span> {uploadedData.dataset.target_column || 'Not detected'}
            </div>
          </div>
          
          <div className="mt-4">
            <h4 className="font-medium text-green-800 mb-2">Sample Data:</h4>
            <div className="overflow-x-auto">
              <table className="min-w-full text-xs">
                <thead>
                  <tr className="bg-green-100">
                    {uploadedData.sample_data[0] && Object.keys(uploadedData.sample_data[0]).map(key => (
                      <th key={key} className="px-2 py-1 text-left font-medium">{key}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {uploadedData.sample_data.slice(0, 3).map((row, idx) => (
                    <tr key={idx} className="border-t border-green-200">
                      {Object.values(row).map((value, i) => (
                        <td key={i} className="px-2 py-1">{String(value)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );

  const renderDatasetsSection = () => (
    <div className="bg-white rounded-lg shadow-lg p-8">
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Datasets & Model Training</h2>
      
      {datasets.length === 0 ? (
        <div className="text-center py-12">
          <p className="text-gray-500">No datasets uploaded yet. Please upload a CSV file first.</p>
        </div>
      ) : (
        <div className="space-y-6">
          {datasets.map((dataset) => (
            <div key={dataset.id} className="border rounded-lg p-6">
              <div className="flex justify-between items-start mb-4">
                <div>
                  <h3 className="text-lg font-semibold text-gray-800">{dataset.name}</h3>
                  <p className="text-sm text-gray-600">
                    {dataset.shape.rows} rows × {dataset.shape.columns} columns
                  </p>
                  <p className="text-sm text-gray-600">
                    Target: {dataset.target_column || 'Not set'}
                  </p>
                </div>
                <div className="space-x-2">
                  <button
                    onClick={() => setSelectedDataset(dataset)}
                    className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700"
                  >
                    Select
                  </button>
                </div>
              </div>
              
              {selectedDataset?.id === dataset.id && (
                <div className="mt-4 p-4 bg-gray-50 rounded">
                  <h4 className="font-medium mb-3">Train ML Models</h4>
                  
                  <div className="mb-4">
                    <label className="block text-sm font-medium text-gray-700 mb-2">
                      Select Target Column (Grade/Score to predict):
                    </label>
                    <select 
                      className="w-full p-2 border border-gray-300 rounded"
                      onChange={(e) => {
                        const updatedDataset = { ...selectedDataset, target_column: e.target.value };
                        setSelectedDataset(updatedDataset);
                      }}
                      value={selectedDataset.target_column || ''}
                    >
                      <option value="">Choose target column...</option>
                      {dataset.columns.map(col => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </div>
                  
                  <button
                    onClick={() => trainModels(dataset.id, selectedDataset.target_column)}
                    disabled={!selectedDataset.target_column || isTraining}
                    className="px-6 py-2 bg-green-600 text-white rounded hover:bg-green-700 disabled:bg-gray-400"
                  >
                    {isTraining ? 'Training Models...' : 'Train Models (Linear Regression, Random Forest, XGBoost)'}
                  </button>
                  
                  {modelResults.length > 0 && (
                    <div className="mt-6">
                      <h4 className="font-medium mb-3">Model Results</h4>
                      <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                          <thead>
                            <tr className="bg-gray-100">
                              <th className="px-3 py-2 text-left">Model</th>
                              <th className="px-3 py-2 text-left">R2 Score</th>
                              <th className="px-3 py-2 text-left">MAE</th>
                              <th className="px-3 py-2 text-left">RMSE</th>
                              <th className="px-3 py-2 text-left">Training Time (s)</th>
                              <th className="px-3 py-2 text-left">Best</th>
                            </tr>
                          </thead>
                          <tbody>
                            {modelResults.map((result, idx) => (
                              <tr key={idx} className="border-t">
                                <td className="px-3 py-2 font-medium">{result.model_name}</td>
                                <td className="px-3 py-2">
                                  <span className={`px-2 py-1 rounded text-xs ${
                                    result.r2_score >= 0.85 ? 'bg-green-100 text-green-800' : 
                                    result.r2_score >= 0.7 ? 'bg-yellow-100 text-yellow-800' : 
                                    'bg-red-100 text-red-800'
                                  }`}>
                                    {result.r2_score.toFixed(3)}
                                  </span>
                                </td>
                                <td className="px-3 py-2">{result.mae.toFixed(3)}</td>
                                <td className="px-3 py-2">{result.rmse.toFixed(3)}</td>
                                <td className="px-3 py-2">{result.training_time.toFixed(2)}</td>
                                <td className="px-3 py-2">
                                  {result.is_best_model && (
                                    <span className="px-2 py-1 bg-blue-100 text-blue-800 rounded text-xs">
                                      ⭐ Best
                                    </span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );

  const renderPredictionSection = () => {
    if (!selectedDataset) {
      return (
        <div className="bg-white rounded-lg shadow-lg p-8">
          <h2 className="text-2xl font-bold text-gray-800 mb-6">Make Predictions</h2>
          <p className="text-gray-500">Please select a dataset and train models first.</p>
        </div>
      );
    }

    const sampleFeatures = {
      'attendance_rate': { type: 'number', min: 0, max: 100, placeholder: '85' },
      'assignment_score': { type: 'number', min: 0, max: 100, placeholder: '78' },
      'participation_score': { type: 'number', min: 0, max: 100, placeholder: '90' },
      'study_hours_per_week': { type: 'number', min: 0, max: 50, placeholder: '15' },
      'previous_grade': { type: 'number', min: 0, max: 100, placeholder: '75' },
      'age': { type: 'number', min: 15, max: 25, placeholder: '18' },
      'gender': { type: 'select', options: ['Male', 'Female', 'Other'], placeholder: 'Male' },
      'parental_education': { type: 'select', options: ['High School', 'Bachelor', 'Master', 'PhD'], placeholder: 'Bachelor' }
    };

    return (
      <div className="bg-white rounded-lg shadow-lg p-8">
        <h2 className="text-2xl font-bold text-gray-800 mb-6">Make Grade Predictions</h2>
        
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div>
            <h3 className="text-lg font-semibold text-gray-800 mb-4">Student Features</h3>
            <div className="space-y-4">
              {Object.entries(sampleFeatures).map(([feature, config]) => (
                <div key={feature}>
                  <label className="block text-sm font-medium text-gray-700 mb-1">
                    {feature.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
                  </label>
                  {config.type === 'select' ? (
                    <select
                      className="w-full p-2 border border-gray-300 rounded"
                      onChange={(e) => handleFeatureChange(feature, e.target.value)}
                      value={predictionFeatures[feature] || ''}
                    >
                      <option value="">Select...</option>
                      {config.options.map(option => (
                        <option key={option} value={option}>{option}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type={config.type}
                      min={config.min}
                      max={config.max}
                      placeholder={config.placeholder}
                      className="w-full p-2 border border-gray-300 rounded"
                      onChange={(e) => handleFeatureChange(feature, config.type === 'number' ? parseFloat(e.target.value) : e.target.value)}
                      value={predictionFeatures[feature] || ''}
                    />
                  )}
                </div>
              ))}
            </div>
            
            <button
              onClick={makePrediction}
              className="w-full mt-6 px-6 py-3 bg-purple-600 text-white rounded hover:bg-purple-700"
            >
              Predict Grade
            </button>
          </div>
          
          <div>
            {predictionResult && (
              <div className="p-6 bg-purple-50 rounded-lg">
                <h3 className="text-lg font-semibold text-purple-800 mb-4">Prediction Result</h3>
                <div className="space-y-2">
                  <div className="text-3xl font-bold text-purple-900">
                    {predictionResult.predicted_grade.toFixed(1)}
                  </div>
                  <div className="text-sm text-purple-700">
                    Model: {predictionResult.model_used}
                  </div>
                  <div className="text-sm text-purple-700">
                    Model Accuracy (R2): {predictionResult.model_accuracy.toFixed(3)}
                  </div>
                </div>
              </div>
            )}
            
            {predictions.length > 0 && (
              <div className="mt-6">
                <h3 className="text-lg font-semibold text-gray-800 mb-4">Recent Predictions</h3>
                <div className="space-y-2 max-h-64 overflow-y-auto">
                  {predictions.slice(-5).reverse().map((pred, idx) => (
                    <div key={idx} className="p-3 bg-gray-50 rounded text-sm">
                      <div className="font-medium">Grade: {pred.predicted_grade.toFixed(1)}</div>
                      <div className="text-gray-600 text-xs">
                        {new Date(pred.predicted_at).toLocaleDateString()}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    );
  };

  const renderVisualizationSection = () => {
    if (modelResults.length === 0) {
      return (
        <div className="bg-white rounded-lg shadow-lg p-8">
          <h2 className="text-2xl font-bold text-gray-800 mb-6">Model Performance & Insights</h2>
          <p className="text-gray-500">Train some models first to see visualizations.</p>
        </div>
      );
    }

    const modelComparisonData = modelResults.map(result => ({
      name: result.model_name.replace(' ', '\n'),
      'R2 Score': result.r2_score,
      'MAE': result.mae,
      'RMSE': result.rmse
    }));

    const featureImportanceData = Object.entries(featureImportance)
      .sort(([,a], [,b]) => b - a)
      .slice(0, 10)
      .map(([feature, importance]) => ({
        feature: feature.replace(/_/g, ' '),
        importance: importance
      }));

    return (
      <div className="bg-white rounded-lg shadow-lg p-8">
        <h2 className="text-2xl font-bold text-gray-800 mb-6">Model Performance & Insights</h2>
        
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div>
            <h3 className="text-lg font-semibold text-gray-800 mb-4">Model Comparison - R2 Scores</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={modelComparisonData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Bar dataKey="R2 Score" fill="#8884d8" />
              </BarChart>
            </ResponsiveContainer>
            
            <div className="mt-4 p-4 bg-gray-50 rounded">
              <h4 className="font-medium text-gray-800">Performance Target</h4>
              <p className="text-sm text-gray-600">
                Target R2 &gt;= 0.85 (Excellent), &gt;= 0.70 (Good), &lt; 0.70 (Needs Improvement)
              </p>
            </div>
          </div>
          
          <div>
            <h3 className="text-lg font-semibold text-gray-800 mb-4">Feature Importance</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={featureImportanceData} layout="horizontal">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="feature" type="category" width={120} />
                <Tooltip />
                <Bar dataKey="importance" fill="#82ca9d" />
              </BarChart>
            </ResponsiveContainer>
            
            <div className="mt-4 p-4 bg-gray-50 rounded">
              <h4 className="font-medium text-gray-800">Top Contributing Factors</h4>
              <p className="text-sm text-gray-600">
                Features with higher importance have more influence on grade predictions.
              </p>
            </div>
          </div>
        </div>
        
        <div className="mt-8">
          <h3 className="text-lg font-semibold text-gray-800 mb-4">Model Metrics Comparison</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={modelComparisonData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="R2 Score" stroke="#8884d8" strokeWidth={2} />
              <Line type="monotone" dataKey="MAE" stroke="#82ca9d" strokeWidth={2} />
              <Line type="monotone" dataKey="RMSE" stroke="#ffc658" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gray-100">
      <div className="bg-white shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center py-6">
            <div>
              <h1 className="text-3xl font-bold text-gray-900">Student Performance Prediction</h1>
              <p className="text-gray-600 mt-1">AI-powered academic performance analysis and prediction system</p>
            </div>
            <div className="text-sm text-gray-500">
              {selectedDataset && (
                <span className="px-3 py-1 bg-blue-100 text-blue-800 rounded-full">
                  Dataset: {selectedDataset.name}
                </span>
              )}
            </div>
          </div>
        </div>
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="mb-8">
          <nav className="flex space-x-8">
            {[
              { id: 'upload', label: 'Upload Dataset', icon: '📊' },
              { id: 'datasets', label: 'Train Models', icon: '🤖' },
              { id: 'predict', label: 'Make Predictions', icon: '🎯' },
              { id: 'visualize', label: 'Performance & Insights', icon: '📈' }
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg font-medium transition-colors ${
                  activeTab === tab.id
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-600 hover:text-blue-600 hover:bg-blue-50'
                }`}
              >
                <span>{tab.icon}</span>
                <span>{tab.label}</span>
              </button>
            ))}
          </nav>
        </div>

        <div>
          {activeTab === 'upload' && renderUploadSection()}
          {activeTab === 'datasets' && renderDatasetsSection()}
          {activeTab === 'predict' && renderPredictionSection()}
          {activeTab === 'visualize' && renderVisualizationSection()}
        </div>
      </div>
    </div>
  );
}

export default App;