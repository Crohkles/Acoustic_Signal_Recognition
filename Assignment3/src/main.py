import os
import time
import struct
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import logging
import argparse
from pathlib import Path
import librosa
import pandas as pd
import pickle
from glob import glob

from utils.HMM import MultiModelHMM
from utils.wav2mfcc import myMFCC

os.makedirs("results", exist_ok=True) 
logging.basicConfig(
    filename='results/training_log.txt',
    filemode='w',
    level=logging.INFO, 
    format='%(asctime)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HMMSpeechRecognizer:
    def __init__(self, config: Dict):
        self.config = config
        self.feature_dim = config.get('feature_dim', 39)
        self.n_models = config.get('n_models', 11) # 0-9 + Zero
        self.state_range = config.get('state_range', (6, 8))
        self.max_iterations = config.get('max_iterations', 10)
        self.data_root = config.get('data_root', '.') 
        self.results = []  # Store performance results
        self.convergence_histories = {}  # Store convergence histories for visualization
        
        # Create directories for results
        os.makedirs("results", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        
    def extract_mfcc_custom(self, filepath: str) -> np.ndarray:
        """Extract MFCC using custom wav2mfcc implementation"""
        try:
            audio, sr = librosa.load(filepath, sr=None)
            # Convert frame_length=400 and frame_shift=160 to seconds
            # Assuming sr=16000: frame_size_sec=400/16000=0.025, frame_shift_sec=160/16000=0.01
            frame_size_sec = 400 / sr if sr > 0 else 0.025
            frame_shift_sec = 160 / sr if sr > 0 else 0.01
            features, _, _, _ = myMFCC(audio, sample_rate=sr, 
                                     frame_size_sec=frame_size_sec, 
                                     frame_shift_sec=frame_shift_sec)
            
            # Add numerical stability checks
            if features is not None:
                # CMN (Cepstral Mean Normalization)
                features = features - np.mean(features, axis=1, keepdims=True)
                
                # Replace any inf/nan values
                features = np.nan_to_num(features, nan=0.0, posinf=50.0, neginf=-50.0)
                # Clip extreme values for numerical stability
                features = np.clip(features, -100.0, 100.0)
            
            return features  # Shape: (39, n_frames)
        except Exception as e:
            logger.error(f"Error extracting custom MFCC from {filepath}: {e}")
            return None
    
    def extract_mfcc_librosa(self, filepath: str) -> np.ndarray:
        """Extract MFCC using librosa"""
        try:
            audio, sr = librosa.load(filepath, sr=None)
            # Extract 13 MFCC coefficients
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=512, hop_length=160)
            # Compute delta and delta-delta
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            # Stack to get 39 features
            features = np.vstack([mfcc, delta, delta2])
            
            # Add numerical stability checks
            if features is not None:
                # CMN (Cepstral Mean Normalization)
                features = features - np.mean(features, axis=1, keepdims=True)
                
                # Replace any inf/nan values
                features = np.nan_to_num(features, nan=0.0, posinf=50.0, neginf=-50.0)
                # Clip extreme values for numerical stability
                features = np.clip(features, -100.0, 100.0)
            
            return features  # Shape: (39, n_frames)
        except Exception as e:
            logger.error(f"Error extracting librosa MFCC from {filepath}: {e}")
            return None

    def load_wav_files_from_directory(self, data_dir: str) -> List[Tuple[int, str]]:
        """Load wav files from directory structure and assign labels"""
        data_list = []
        
        # Define label mapping based on filename patterns
        digit_map = {
            '1': 1, '2': 2, '3': 3, '4': 4, '5': 5,
            '6': 6, '7': 7, '8': 8, '9': 9,
            'O': 0,  # Oh (pronounced as zero)
            'Z': 10  # Zero
        }
        
        # Search for wav files in the directory structure
        wav_files = glob(os.path.join(data_dir, "**", "*.wav"), recursive=True)
        
        for filepath in wav_files:
            filename = os.path.basename(filepath)
            # Extract digit from filename (first character before A/B)
            digit_char = filename[0]  # e.g., '1' from '1A_endpt.wav'
            
            if digit_char in digit_map:
                label_idx = digit_map[digit_char]
                data_list.append((label_idx, filepath))
        
        logger.info(f"Found {len(data_list)} wav files in {data_dir}")
        return data_list

    def load_dataset(self, data_dir: str, feature_method: str = 'custom') -> List[Tuple[int, np.ndarray]]:
        """Load dataset with specified feature extraction method"""
        raw_list = self.load_wav_files_from_directory(data_dir)
        dataset = []
        logger.info(f"Loading features from {data_dir} using {feature_method} method...")
        
        extract_func = self.extract_mfcc_custom if feature_method == 'custom' else self.extract_mfcc_librosa
        
        for label, path in raw_list:
            feats = extract_func(path)
            if feats is not None:
                dataset.append((label, feats))
                
        logger.info(f"Loaded {len(dataset)} samples using {feature_method} method.")
        return dataset

    def save_model(self, model: MultiModelHMM, filename: str):
        """Save trained model to disk"""
        filepath = os.path.join("models", filename)
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")

    def run(self):
        """Run experiments with both feature extraction methods"""
        feature_methods = ['custom', 'librosa']
        
        train_dir = os.path.join(self.data_root, 'isolated_digits_ti_train_endpt')
        test_dir = os.path.join(self.data_root, 'isolated_digits_ti_test_endpt')
        
        for method in feature_methods:
            logger.info(f"\n{'='*50}")
            logger.info(f"RUNNING EXPERIMENTS WITH {method.upper()} MFCC")
            logger.info(f"{'='*50}")
            
            # Load data with specified feature extraction method
            start_time = time.time()
            train_data = self.load_dataset(train_dir, method)
            test_data = self.load_dataset(test_dir, method)
            data_load_time = time.time() - start_time
            
            if not train_data or not test_data:
                logger.error(f"Failed to load data for {method} method")
                continue

            method_results = {}
            
            # Loop through state range
            for n_states in range(self.config['state_range'][0], self.config['state_range'][1] + 1):
                logger.info(f"\n--- Training with {n_states} states ({method} MFCC) ---")
                
                # Labels: 0-9 and Zero (Total 11 models)
                labels = [str(i) for i in range(10)] + ['Zero']
                hmm_set = MultiModelHMM(self.n_models, n_states, self.feature_dim, labels)
                
                # Training
                train_start = time.time()
                try:
                    # Train models and get convergence history
                    convergence_history = hmm_set.train_all_models(train_data, max_iterations=self.max_iterations)
                    train_time = time.time() - train_start
                    
                    # Store convergence history for the first state configuration of each method
                    history_key = f"{method}_states{n_states}"
                    if method not in self.convergence_histories:
                        # Only store the first one for each method to avoid too many plots
                        self.convergence_histories[method] = {
                            'history': convergence_history,
                            'n_states': n_states
                        }
                    
                    # Save the trained model immediately
                    model_filename = f"hmm_{method}_states{n_states}.pkl"
                    self.save_model(hmm_set, model_filename)
                    
                except Exception as e:
                    logger.error(f"Training failed for {n_states} states: {e}")
                    continue
                
                # Testing
                test_start = time.time()
                correct = 0
                total = len(test_data)
                predictions = []
                true_labels = []
                
                for true_lbl, feats in test_data:
                    pred_lbl, score = hmm_set.recognize(feats)
                    predictions.append(pred_lbl)
                    true_labels.append(true_lbl)
                    if pred_lbl == true_lbl:
                        correct += 1
                
                test_time = time.time() - test_start
                accuracy = (correct / total) * 100 if total > 0 else 0
                
                # Store results
                result = {
                    'method': method,
                    'n_states': n_states,
                    'accuracy': accuracy,
                    'train_time': train_time,
                    'test_time': test_time,
                    'data_load_time': data_load_time,
                    'n_train_samples': len(train_data),
                    'n_test_samples': len(test_data)
                }
                
                self.results.append(result)
                method_results[n_states] = accuracy
                
                # Save partial results to CSV in case of crash
                temp_df = pd.DataFrame(self.results)
                temp_df.to_csv("results/partial_results.csv", index=False, float_format='%.2f')
                
                logger.info(f"States: {n_states}, Accuracy: {accuracy:.2f}%, "
                           f"Train Time: {train_time:.2f}s, Test Time: {test_time:.2f}s")
            
            self.plot_results(method_results, method)
        
        # Plot convergence histories
        self.plot_convergence_histories()
        
        # Generate performance comparison report
        self.generate_performance_report()

    def plot_results(self, accuracies: Dict[int, float], method: str):
        """Plot accuracy results for a specific method"""
        states = sorted(accuracies.keys())
        accs = [accuracies[s] for s in states]
        
        plt.figure(figsize=(10, 6))
        plt.plot(states, accs, 'o-', linewidth=2, markersize=8)
        plt.xlabel('Number of States')
        plt.ylabel('Accuracy (%)')
        plt.title(f'HMM Recognition Rate ({method.upper()} MFCC)')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 100)
        
        # Add value labels on points
        for i, (state, acc) in enumerate(zip(states, accs)):
            plt.annotate(f'{acc:.1f}%', (state, acc), 
                        textcoords="offset points", xytext=(0,10), ha='center')
        
        plt.tight_layout()
        plt.savefig(f'results/accuracy_{method}_mfcc.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_convergence_histories(self):
        """Plot training convergence curves for both MFCC methods"""
        if not self.convergence_histories:
            logger.warning("No convergence histories to plot")
            return
        
        # Create subplot for each method
        n_methods = len(self.convergence_histories)
        if n_methods == 0:
            return
            
        fig, axes = plt.subplots(1, n_methods, figsize=(6*n_methods, 5))
        if n_methods == 1:
            axes = [axes]
        
        for idx, (method, data) in enumerate(self.convergence_histories.items()):
            history = data['history']
            n_states = data['n_states']
            
            ax = axes[idx]
            
            # Plot convergence curves for each model (digit)
            colors = plt.cm.tab10(np.linspace(0, 1, len(history)))
            
            for model_idx, (model_name, ll_history) in enumerate(history.items()):
                if ll_history:  # Only plot if history exists
                    iterations = range(1, len(ll_history) + 1)
                    ax.plot(iterations, ll_history, 'o-', 
                           color=colors[model_idx], alpha=0.7,
                           linewidth=1.5, markersize=4,
                           label=f'Model {model_name}')
            
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Log Likelihood')
            ax.set_title(f'{method.upper()} MFCC Training Convergence\n({n_states} states)')
            ax.grid(True, alpha=0.3)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            # Improve y-axis formatting
            ax.ticklabel_format(style='scientific', axis='y', scilimits=(-3, 3))
        
        plt.tight_layout()
        plt.savefig('results/training_convergence.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Training convergence plots saved to results/training_convergence.png")
    
    def generate_performance_report(self):
        """Generate comprehensive performance comparison report"""
        if not self.results:
            logger.warning("No results to report")
            return
        
        # Convert results to DataFrame for easier analysis
        df = pd.DataFrame(self.results)
        
        print("\n" + "="*80)
        print("PERFORMANCE COMPARISON REPORT")
        print("="*80)
        
        # Summary statistics by method
        print("\n1. ACCURACY SUMMARY BY METHOD:")
        print("-" * 40)
        for method in df['method'].unique():
            method_data = df[df['method'] == method]
            best_acc = method_data['accuracy'].max()
            best_states = method_data[method_data['accuracy'] == best_acc]['n_states'].iloc[0]
            avg_acc = method_data['accuracy'].mean()
            
            print(f"{method.upper()} MFCC:")
            print(f"  Best Accuracy: {best_acc:.2f}% (at {best_states} states)")
            print(f"  Average Accuracy: {avg_acc:.2f}%")
        
        # Time performance comparison
        print("\n2. TIME PERFORMANCE COMPARISON:")
        print("-" * 40)
        for method in df['method'].unique():
            method_data = df[df['method'] == method]
            avg_train_time = method_data['train_time'].mean()
            avg_test_time = method_data['test_time'].mean()
            data_load_time = method_data['data_load_time'].iloc[0]
            
            print(f"{method.upper()} MFCC:")
            print(f"  Data Loading Time: {data_load_time:.2f}s")
            print(f"  Average Training Time: {avg_train_time:.2f}s")
            print(f"  Average Testing Time: {avg_test_time:.2f}s")
        
        # Detailed results table
        print("\n3. DETAILED RESULTS:")
        print("-" * 80)
        print(df.to_string(index=False, float_format='%.2f'))
        
        # Save results to CSV
        csv_filename = 'results/performance_comparison.csv'
        df.to_csv(csv_filename, index=False, float_format='%.2f')
        print(f"\nDetailed results saved to: {csv_filename}")
        
        # Create comparison plot
        self.create_comparison_plot(df)
    
    def create_comparison_plot(self, df):
        """Create comparison plot for both methods"""
        plt.figure(figsize=(12, 8))
        
        for method in df['method'].unique():
            method_data = df[df['method'] == method].sort_values('n_states')
            plt.plot(method_data['n_states'], method_data['accuracy'], 
                    'o-', linewidth=2, markersize=8, label=f'{method.upper()} MFCC')
        
        plt.xlabel('Number of States')
        plt.ylabel('Accuracy (%)')
        plt.title('HMM Recognition Rate Comparison: Custom vs Librosa MFCC')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig('results/mfcc_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='HMM Speech Recognition with MFCC Comparison')
    parser.add_argument('--data_root', default='.', 
                       help='Data directory containing train and test folders')
    parser.add_argument('--states_min', type=int, default=6, 
                       help='Minimum number of HMM states')
    parser.add_argument('--states_max', type=int, default=10, 
                       help='Maximum number of HMM states')
    parser.add_argument('--max_iterations', type=int, default=10, 
                       help='Maximum EM iterations')
    args = parser.parse_args()
    
    config = {
        'feature_dim': 39,
        'n_models': 11,  # 0-9 + Zero
        'state_range': (args.states_min, args.states_max),
        'max_iterations': args.max_iterations,
        'data_root': args.data_root,
    }
    
    recognizer = HMMSpeechRecognizer(config)
    recognizer.run()

if __name__ == '__main__':
    main()