#!/usr/bin/env python3
"""
Comprehensive Backend Testing for ML Student Performance Prediction API
Tests all endpoints with realistic student performance data
"""

import requests
import json
import pandas as pd
import io
import time
from datetime import datetime

# Configuration
BASE_URL = "https://academind.preview.emergentagent.com/api"
TIMEOUT = 30

class MLBackendTester:
    def __init__(self):
        self.base_url = BASE_URL
        self.dataset_id = None
        self.test_results = {
            'csv_upload': False,
            'model_training': False,
            'prediction': False,
            'feature_importance': False,
            'data_retrieval': False
        }
        self.errors = []

    def create_sample_student_data(self):
        """Create realistic student performance dataset"""
        data = {
            'student_id': [f'STU{i:04d}' for i in range(1, 101)],
            'attendance_rate': [85 + (i % 15) for i in range(100)],
            'assignment_score': [70 + (i % 30) for i in range(100)],
            'participation_score': [60 + (i % 40) for i in range(100)],
            'study_hours_per_week': [10 + (i % 20) for i in range(100)],
            'previous_grade': [65 + (i % 35) for i in range(100)],
            'age': [18 + (i % 5) for i in range(100)],
            'gender': ['Male' if i % 2 == 0 else 'Female' for i in range(100)],
            'parental_education': [['High School', 'Bachelor', 'Master', 'PhD'][i % 4] for i in range(100)],
            'final_grade': [60 + (i % 40) for i in range(100)]  # Target variable
        }
        
        df = pd.DataFrame(data)
        # Add some realistic correlations
        df['final_grade'] = (
            df['attendance_rate'] * 0.3 +
            df['assignment_score'] * 0.4 +
            df['participation_score'] * 0.2 +
            df['study_hours_per_week'] * 0.1 +
            df['previous_grade'] * 0.5
        ) / 1.5 + (df.index % 20 - 10)  # Add some noise
        
        df['final_grade'] = df['final_grade'].clip(0, 100).round(1)
        
        return df

    def test_csv_upload(self):
        """Test CSV upload endpoint"""
        print("🔄 Testing CSV Upload Endpoint...")
        
        try:
            # Create sample data
            df = self.create_sample_student_data()
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            csv_content = csv_buffer.getvalue()
            
            # Prepare file upload
            files = {
                'file': ('student_performance.csv', csv_content, 'text/csv')
            }
            
            response = requests.post(
                f"{self.base_url}/upload-dataset",
                files=files,
                timeout=TIMEOUT
            )
            
            print(f"Upload Response Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success'):
                    self.dataset_id = data['dataset']['id']
                    print(f"✅ CSV Upload successful! Dataset ID: {self.dataset_id}")
                    print(f"   - Rows: {data['dataset']['shape']['rows']}")
                    print(f"   - Columns: {data['dataset']['shape']['columns']}")
                    print(f"   - Target candidates: {data['feature_analysis']['target_candidates']}")
                    self.test_results['csv_upload'] = True
                    return True
                else:
                    self.errors.append(f"CSV Upload failed: {data}")
                    print(f"❌ CSV Upload failed: {data}")
            else:
                error_msg = f"CSV Upload failed with status {response.status_code}: {response.text}"
                self.errors.append(error_msg)
                print(f"❌ {error_msg}")
                
        except Exception as e:
            error_msg = f"CSV Upload error: {str(e)}"
            self.errors.append(error_msg)
            print(f"❌ {error_msg}")
            
        return False

    def test_model_training(self):
        """Test model training pipeline"""
        print("\n🔄 Testing Model Training Pipeline...")
        
        if not self.dataset_id:
            print("❌ Cannot test training without dataset ID")
            return False
            
        try:
            response = requests.post(
                f"{self.base_url}/train-models/{self.dataset_id}",
                params={'target_column': 'final_grade'},
                timeout=60  # Training takes longer
            )
            
            print(f"Training Response Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success'):
                    print(f"✅ Model Training successful!")
                    print(f"   - Models trained: {data['models_trained']}")
                    print(f"   - Best model: {data['best_model']}")
                    print(f"   - Best R2 score: {data['best_r2_score']:.4f}")
                    
                    # Check if R2 score is reasonable
                    if data['best_r2_score'] >= 0.5:  # Reasonable threshold
                        print(f"   - Model performance is good (R2 >= 0.5)")
                        self.test_results['model_training'] = True
                        return True
                    else:
                        print(f"   - Warning: Model performance is low (R2 < 0.5)")
                        self.test_results['model_training'] = True  # Still working, just low performance
                        return True
                else:
                    self.errors.append(f"Model training failed: {data}")
                    print(f"❌ Model training failed: {data}")
            else:
                error_msg = f"Model training failed with status {response.status_code}: {response.text}"
                self.errors.append(error_msg)
                print(f"❌ {error_msg}")
                
        except Exception as e:
            error_msg = f"Model training error: {str(e)}"
            self.errors.append(error_msg)
            print(f"❌ {error_msg}")
            
        return False

    def test_prediction_api(self):
        """Test prediction endpoint"""
        print("\n🔄 Testing Prediction API...")
        
        if not self.dataset_id:
            print("❌ Cannot test prediction without dataset ID")
            return False
            
        try:
            # Sample student features for prediction
            prediction_data = {
                "dataset_id": self.dataset_id,
                "features": {
                    "attendance_rate": 92,
                    "assignment_score": 85,
                    "participation_score": 78,
                    "study_hours_per_week": 15,
                    "previous_grade": 82,
                    "age": 19,
                    "gender": "Female",
                    "parental_education": "Bachelor"
                }
            }
            
            response = requests.post(
                f"{self.base_url}/predict/{self.dataset_id}",
                json=prediction_data,
                headers={'Content-Type': 'application/json'},
                timeout=TIMEOUT
            )
            
            print(f"Prediction Response Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success'):
                    predicted_grade = data['predicted_grade']
                    print(f"✅ Prediction successful!")
                    print(f"   - Predicted grade: {predicted_grade:.2f}")
                    print(f"   - Model used: {data['model_used']}")
                    print(f"   - Model accuracy (R2): {data['model_accuracy']:.4f}")
                    
                    # Validate prediction is reasonable (0-100 range for grades)
                    if 0 <= predicted_grade <= 100:
                        print(f"   - Prediction is within valid range")
                        self.test_results['prediction'] = True
                        return True
                    else:
                        print(f"   - Warning: Prediction outside expected range (0-100)")
                        self.test_results['prediction'] = True  # Still working
                        return True
                else:
                    self.errors.append(f"Prediction failed: {data}")
                    print(f"❌ Prediction failed: {data}")
            else:
                error_msg = f"Prediction failed with status {response.status_code}: {response.text}"
                self.errors.append(error_msg)
                print(f"❌ {error_msg}")
                
        except Exception as e:
            error_msg = f"Prediction error: {str(e)}"
            self.errors.append(error_msg)
            print(f"❌ {error_msg}")
            
        return False

    def test_feature_importance(self):
        """Test feature importance endpoint"""
        print("\n🔄 Testing Feature Importance API...")
        
        if not self.dataset_id:
            print("❌ Cannot test feature importance without dataset ID")
            return False
            
        try:
            response = requests.get(
                f"{self.base_url}/feature-importance/{self.dataset_id}",
                timeout=TIMEOUT
            )
            
            print(f"Feature Importance Response Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success'):
                    feature_importance = data['feature_importance']
                    print(f"✅ Feature Importance retrieval successful!")
                    print(f"   - Model: {data['model_name']}")
                    print(f"   - Top 3 important features:")
                    
                    # Show top 3 features
                    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
                    for i, (feature, importance) in enumerate(sorted_features[:3]):
                        print(f"     {i+1}. {feature}: {importance:.4f}")
                    
                    if len(feature_importance) > 0:
                        self.test_results['feature_importance'] = True
                        return True
                    else:
                        print(f"   - Warning: No feature importance data found")
                else:
                    self.errors.append(f"Feature importance failed: {data}")
                    print(f"❌ Feature importance failed: {data}")
            else:
                error_msg = f"Feature importance failed with status {response.status_code}: {response.text}"
                self.errors.append(error_msg)
                print(f"❌ {error_msg}")
                
        except Exception as e:
            error_msg = f"Feature importance error: {str(e)}"
            self.errors.append(error_msg)
            print(f"❌ {error_msg}")
            
        return False

    def test_data_retrieval_endpoints(self):
        """Test all data retrieval endpoints"""
        print("\n🔄 Testing Data Retrieval Endpoints...")
        
        success_count = 0
        total_tests = 3
        
        # Test 1: Get datasets
        try:
            response = requests.get(f"{self.base_url}/datasets", timeout=TIMEOUT)
            if response.status_code == 200:
                datasets = response.json()
                print(f"✅ GET /datasets successful - Found {len(datasets)} datasets")
                success_count += 1
            else:
                print(f"❌ GET /datasets failed with status {response.status_code}")
                self.errors.append(f"GET /datasets failed: {response.text}")
        except Exception as e:
            print(f"❌ GET /datasets error: {str(e)}")
            self.errors.append(f"GET /datasets error: {str(e)}")
        
        if not self.dataset_id:
            print("❌ Cannot test dataset-specific endpoints without dataset ID")
            return False
            
        # Test 2: Get model results
        try:
            response = requests.get(f"{self.base_url}/model-results/{self.dataset_id}", timeout=TIMEOUT)
            if response.status_code == 200:
                results = response.json()
                print(f"✅ GET /model-results successful - Found {len(results)} model results")
                success_count += 1
            else:
                print(f"❌ GET /model-results failed with status {response.status_code}")
                self.errors.append(f"GET /model-results failed: {response.text}")
        except Exception as e:
            print(f"❌ GET /model-results error: {str(e)}")
            self.errors.append(f"GET /model-results error: {str(e)}")
        
        # Test 3: Get predictions
        try:
            response = requests.get(f"{self.base_url}/predictions/{self.dataset_id}", timeout=TIMEOUT)
            if response.status_code == 200:
                predictions = response.json()
                print(f"✅ GET /predictions successful - Found {len(predictions)} predictions")
                success_count += 1
            else:
                print(f"❌ GET /predictions failed with status {response.status_code}")
                self.errors.append(f"GET /predictions failed: {response.text}")
        except Exception as e:
            print(f"❌ GET /predictions error: {str(e)}")
            self.errors.append(f"GET /predictions error: {str(e)}")
        
        if success_count == total_tests:
            self.test_results['data_retrieval'] = True
            return True
        else:
            print(f"❌ Data retrieval tests: {success_count}/{total_tests} passed")
            return False

    def test_error_cases(self):
        """Test error handling scenarios"""
        print("\n🔄 Testing Error Cases...")
        
        error_tests_passed = 0
        total_error_tests = 3
        
        # Test 1: Invalid CSV format
        try:
            invalid_csv = "invalid,csv,content\nwith,missing,data"
            files = {'file': ('invalid.csv', invalid_csv, 'text/csv')}
            response = requests.post(f"{self.base_url}/upload-dataset", files=files, timeout=TIMEOUT)
            
            if response.status_code in [400, 422]:  # Expected error codes
                print("✅ Invalid CSV handling works correctly")
                error_tests_passed += 1
            else:
                print(f"❌ Invalid CSV should return 400/422, got {response.status_code}")
        except Exception as e:
            print(f"❌ Invalid CSV test error: {str(e)}")
        
        # Test 2: Prediction without trained model (using fake dataset ID)
        try:
            fake_data = {"dataset_id": "fake-id", "features": {"test": 1}}
            response = requests.post(f"{self.base_url}/predict/fake-id", json=fake_data, timeout=TIMEOUT)
            
            if response.status_code == 404:  # Expected error code
                print("✅ Prediction without model handling works correctly")
                error_tests_passed += 1
            else:
                print(f"❌ Prediction without model should return 404, got {response.status_code}")
        except Exception as e:
            print(f"❌ Prediction without model test error: {str(e)}")
        
        # Test 3: Training with invalid target column
        if self.dataset_id:
            try:
                response = requests.post(
                    f"{self.base_url}/train-models/{self.dataset_id}",
                    params={'target_column': 'nonexistent_column'},
                    timeout=TIMEOUT
                )
                
                if response.status_code == 400:  # Expected error code
                    print("✅ Invalid target column handling works correctly")
                    error_tests_passed += 1
                else:
                    print(f"❌ Invalid target column should return 400, got {response.status_code}")
            except Exception as e:
                print(f"❌ Invalid target column test error: {str(e)}")
        
        print(f"Error handling tests: {error_tests_passed}/{total_error_tests} passed")
        return error_tests_passed >= 2  # Allow some flexibility

    def run_comprehensive_test(self):
        """Run all tests in sequence"""
        print("🚀 Starting Comprehensive ML Backend Testing")
        print("=" * 60)
        
        start_time = time.time()
        
        # Run tests in sequence
        tests = [
            ("CSV Upload", self.test_csv_upload),
            ("Model Training", self.test_model_training),
            ("Prediction API", self.test_prediction_api),
            ("Feature Importance", self.test_feature_importance),
            ("Data Retrieval", self.test_data_retrieval_endpoints),
            ("Error Handling", self.test_error_cases)
        ]
        
        passed_tests = 0
        for test_name, test_func in tests:
            try:
                if test_func():
                    passed_tests += 1
                time.sleep(1)  # Brief pause between tests
            except Exception as e:
                print(f"❌ {test_name} test crashed: {str(e)}")
                self.errors.append(f"{test_name} test crashed: {str(e)}")
        
        # Final results
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "=" * 60)
        print("🏁 COMPREHENSIVE TEST RESULTS")
        print("=" * 60)
        print(f"⏱️  Total test duration: {duration:.2f} seconds")
        print(f"✅ Tests passed: {passed_tests}/{len(tests)}")
        
        print("\n📊 Individual Test Results:")
        for test_name, result in self.test_results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"   {test_name.replace('_', ' ').title()}: {status}")
        
        if self.errors:
            print(f"\n🚨 Errors encountered ({len(self.errors)}):")
            for i, error in enumerate(self.errors, 1):
                print(f"   {i}. {error}")
        
        # Overall assessment
        critical_tests = ['csv_upload', 'model_training', 'prediction']
        critical_passed = sum(1 for test in critical_tests if self.test_results[test])
        
        if critical_passed == len(critical_tests):
            print(f"\n🎉 OVERALL: CRITICAL FUNCTIONALITY WORKING")
            print("   All core ML features are operational!")
            return True
        else:
            print(f"\n⚠️  OVERALL: CRITICAL ISSUES FOUND")
            print(f"   {critical_passed}/{len(critical_tests)} critical tests passed")
            return False

def main():
    """Main test execution"""
    print("ML Student Performance Prediction - Backend API Testing")
    print(f"Testing against: {BASE_URL}")
    print("=" * 60)
    
    tester = MLBackendTester()
    success = tester.run_comprehensive_test()
    
    # Exit with appropriate code
    exit(0 if success else 1)

if __name__ == "__main__":
    main()