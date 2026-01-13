import numpy as np
from scipy.special import logsumexp
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)

class HMM:
    """
    Hidden Markov Model class for isolated word speech recognition
    Use Single Gaussian Distribution and E-M algorithm for parameter estimation
    
    Attributes:
        n_states (int): HMM's states count (excluding START and END)
        n_features (int): feature dimension (normally 39-div MFCC)
        means (np.ndarray): the mu value for Gaussian Distribution [n_features, n_states]
        variances (np.ndarray): the var for Gaussian Distribution [n_features, n_states] 
        transition_probs (np.ndarray): state transition matrix [n_states+2, n_states+2]
                                     including START(index 0) and END(index n_states+1)
    """
    
    def __init__(self, n_states: int, n_features: int):
        """
        Initialize HMM model
        """
        self.n_states = n_states
        self.n_features = n_features
        
        self.start_idx = 0
        self.end_idx = n_states + 1

        self.means = np.zeros((n_features, n_states))
        self.variances = np.zeros((n_features, n_states))
        
        self.transition_probs = np.zeros((n_states + 2, n_states + 2))
    
    def initialize_from_data(self, features_list: List[np.ndarray]) -> None:
        """
        Initialize HMM params from training data
        """
        sum_of_features = np.zeros(self.n_features)
        sum_of_features_square = np.zeros(self.n_features)
        num_of_total_frames = 0
        
        for features in features_list:
            curr_features = features

            # Ensure shape is (n_features, n_frames)
            if curr_features.shape[0] != self.n_features and curr_features.shape[1] == self.n_features:
                curr_features = curr_features.T
                
            if curr_features.shape[0] != self.n_features:
                raise ValueError(f"Unexpected feature dimension: \nExpected:{self.n_features}\nGot:{curr_features.shape[0]}")
            
            sum_of_features += np.sum(curr_features, axis=1)
            sum_of_features_square += np.sum(curr_features**2, axis=1)
            num_of_total_frames += curr_features.shape[1]

        global_mean = sum_of_features / num_of_total_frames
        global_variance = (sum_of_features_square / num_of_total_frames) - (global_mean ** 2)
        
        # Safety: Ensure variance is positive
        global_variance = np.maximum(global_variance, 1e-5)

        # Broadcast global stats to all states
        self.means[:, :] = global_mean[:, np.newaxis]
        self.variances[:, :] = global_variance[:, np.newaxis]

        # Initialize Left-to-Right Transition Matrix
        self.transition_probs.fill(0.0)
        self.transition_probs[self.start_idx, 1] = 1.0 # START -> State 1

        for i in range(1, self.n_states + 1):
            if i < self.n_states:  # Not the last state
                self.transition_probs[i, i] = 0.6  # Self-transition
                self.transition_probs[i, i + 1] = 0.4  # Forward transition
            else:  # Last state transitions to END
                self.transition_probs[i, i] = 0.6  # Self-transition
                self.transition_probs[i, self.end_idx] = 0.4  # To END state
        
        # END state stays in END
        self.transition_probs[self.end_idx, self.end_idx] = 1.0
    
    def log_gaussian_pdf(self, features: np.ndarray, state_idx: int) -> np.ndarray:
        # Note: state_idx passed here is 0..n_states-1 (internal index for means/vars)
        mu = self.means[:, state_idx][:, np.newaxis]
        var = self.variances[:, state_idx][:, np.newaxis]
        
        # Add numerical stability
        var = np.maximum(var, 1e-6)  # Prevent very small variances

        const_term = self.n_features * np.log(2 * np.pi)
        log_det_term = np.sum(np.log(var))

        diff = features - mu
        distance_matrix = diff**2 / var
        distance_term = np.sum(distance_matrix, axis=0)
        
        log_prob = -0.5 * (const_term + log_det_term + distance_term)
        
        # Clip extreme values for numerical stability
        log_prob = np.clip(log_prob, -700.0, 50.0)

        return log_prob
    
    def _compute_emission_probs(self, features: np.ndarray) -> np.ndarray:
        """Compute emission probs for all states over all frames"""
        n_frames = features.shape[1]
        emission_probs = np.zeros((self.n_states, n_frames))
        for i in range(self.n_states):
            emission_probs[i, :] = self.log_gaussian_pdf(features, i)
        return emission_probs
    
    def forward_algorithm(self, features: np.ndarray) -> Tuple[np.ndarray, float]:
        n_frames = features.shape[1]
        total_states = self.n_states + 2

        log_alpha = np.full((total_states, n_frames + 1), -np.inf)

        # log_b shape: (n_states, n_frames). Indices 0..N-1
        log_b = self._compute_emission_probs(features)

        with np.errstate(divide='ignore'):
            log_A = np.log(self.transition_probs)

        # Initialization (t=0)
        for j in range(1, self.n_states + 1):
            log_alpha[j, 0] = log_A[self.start_idx, j] + log_b[j - 1, 0]
        
        # Recursion (t=1 to T-1)
        for t in range(1, n_frames):
            for j in range(1, self.n_states + 1):
                prev_alpha = log_alpha[1:self.n_states + 1, t - 1]
                trans_to_j = log_A[1:self.n_states + 1, j]
                log_alpha[j, t] = logsumexp(prev_alpha + trans_to_j) + log_b[j - 1, t]

        # Termination
        last_frame_alpha = log_alpha[1:self.n_states + 1, n_frames - 1]
        to_end_trans = log_A[1:self.n_states + 1, self.end_idx]
        
        log_likelihood = logsumexp(last_frame_alpha + to_end_trans)
        log_alpha[self.end_idx, n_frames] = log_likelihood
        
        return log_alpha, log_likelihood
    
    def backward_algorithm(self, features: np.ndarray) -> np.ndarray:
        n_frames = features.shape[1]
        total_states = self.n_states + 2

        log_beta = np.full((total_states, n_frames + 1), -np.inf)
        log_b = self._compute_emission_probs(features)

        with np.errstate(divide='ignore'):
            log_A = np.log(self.transition_probs)

        # Initialization (t=T-1)
        for i in range(1, self.n_states + 1):
            log_beta[i, n_frames - 1] = log_A[i, self.end_idx]

        # Recursion (t=T-2 down to 0)
        for t in range(n_frames - 2, -1, -1):
            for i in range(1, self.n_states + 1):
                next_beta = log_beta[1:self.n_states + 1, t + 1]
                trans_from_i = log_A[i, 1:self.n_states + 1]
                
                emission_next = log_b[:, t + 1]
                
                log_beta[i, t] = logsumexp(trans_from_i + emission_next + next_beta)
                
        return log_beta
    
    def compute_gamma_xi(self, features: np.ndarray, log_alpha: np.ndarray, 
                        log_beta: np.ndarray, log_likelihood: float) -> Tuple[np.ndarray, np.ndarray]:
        n_frames = features.shape[1]
        total_states = self.n_states + 2
        
        # Add numerical stability check
        if not np.isfinite(log_likelihood):
            logger.warning("Invalid log_likelihood detected, using fallback")
            log_likelihood = -1e10
        
        log_gamma = log_alpha + log_beta - log_likelihood
        # Clip to prevent overflow/underflow
        log_gamma = np.clip(log_gamma, -700.0, 50.0)
        gamma = np.exp(log_gamma)

        log_xi = np.full((total_states, total_states, n_frames), -np.inf)

        log_b = self._compute_emission_probs(features)
        with np.errstate(divide='ignore'):
            log_A = np.log(self.transition_probs)

        # Compute Xi for t=0 to T-2
        for t in range(n_frames - 1):
            for i in range(1, self.n_states + 1):
                for j in range(1, self.n_states + 1):
                    log_xi[i, j, t] = (log_alpha[i, t] + log_A[i, j] + 
                                       log_b[j - 1, t + 1] + log_beta[j, t + 1] - log_likelihood)
        
        # Compute Xi for t=T-1 (Transition to End state)
        t_end = n_frames - 1
        for i in range(1, self.n_states + 1):
            log_xi[i, self.end_idx, t_end] = (log_alpha[i, t_end] + log_A[i, self.end_idx] - log_likelihood)
        
        xi = np.exp(log_xi)

        return gamma, xi
        
    def m_step_single_utterance(self, features: np.ndarray, gamma: np.ndarray, 
                               xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mean_numerator = np.zeros((self.n_features, self.n_states))
        var_numerator = np.zeros((self.n_features, self.n_states))
        trans_numerator = np.zeros((self.n_states + 2, self.n_states + 2))
        denominator = np.zeros(self.n_states)

        for j in range(self.n_states):
            state_id = j + 1 # Map internal 0..N-1 to global 1..N

            g = gamma[state_id, :features.shape[1]] 
            
            denominator[j] = np.sum(g)
            mean_numerator[:, j] = np.sum(features * g, axis=1)
            var_numerator[:, j] = np.sum(features**2 * g, axis=1)
            
        trans_numerator = np.sum(xi, axis=2)

        return mean_numerator, var_numerator, trans_numerator, denominator
    
    def update_parameters(self, mean_numerators: List[np.ndarray], var_numerators: List[np.ndarray],
                         trans_numerators: List[np.ndarray], denominators: List[np.ndarray]) -> None:
        
        sum_mean_num = np.sum(mean_numerators, axis=0)
        sum_var_num = np.sum(var_numerators, axis=0)
        sum_trans_num = np.sum(trans_numerators, axis=0)
        sum_denom = np.sum(denominators, axis=0)

        for j in range(self.n_states):
            denom = sum_denom[j] + 1e-10 # Prevent division by zero
            
            new_mean = sum_mean_num[:, j] / denom
            self.means[:, j] = new_mean

            expected_x2 = sum_var_num[:, j] / denom
            new_var = expected_x2 - new_mean**2
            
            self.variances[:, j] = np.maximum(new_var, 1e-5)

        for i in range(1, self.n_states + 1):
            row_sum = np.sum(sum_trans_num[i, :])
            if row_sum > 0:
                self.transition_probs[i, :] = sum_trans_num[i, :] / row_sum

        self.transition_probs[self.end_idx, :] = 0.0
        self.transition_probs[self.end_idx, self.end_idx] = 1.0

    def train_single_model(self, features_list: List[np.ndarray], max_iterations: int = 30,
                          convergence_threshold: float = 1e-4) -> List[float]:
        self.initialize_from_data(features_list)
        
        prev_ll = -np.inf
        log_likelihood_history = []
        
        for iteration in range(max_iterations):
            total_ll = 0

            all_mean_nums = []
            all_var_nums = []
            all_trans_nums = []
            all_denoms = []

            for features in features_list:
                # Transpose if necessary
                if features.shape[0] != self.n_features: 
                    features = features.T
                
                log_alpha, ll = self.forward_algorithm(features)
                
                # Check for numerical issues
                if not np.isfinite(ll):
                    logger.warning(f"Invalid log-likelihood: {ll}, skipping this utterance")
                    continue
                    
                total_ll += ll
                
                log_beta = self.backward_algorithm(features)
                gamma, xi = self.compute_gamma_xi(features, log_alpha, log_beta, ll)

                m_num, v_num, t_num, den = self.m_step_single_utterance(features, gamma, xi)

                all_mean_nums.append(m_num)
                all_var_nums.append(v_num)
                all_trans_nums.append(t_num)
                all_denoms.append(den)
            
            log_likelihood_history.append(total_ll)
            logger.info(f"Iteration {iteration + 1}: Log Likelihood = {total_ll:.4f}")

            # Check convergence
            if abs(total_ll - prev_ll) < convergence_threshold:
                logger.info("Converged.")
                break
            prev_ll = total_ll
            
            # M-Step
            self.update_parameters(all_mean_nums, all_var_nums, all_trans_nums, all_denoms)
            
        return log_likelihood_history
    
    def viterbi_decode(self, features: np.ndarray) -> Tuple[float, List[int]]:
        """
        Viterbi Algorithm with Path Backtracking
        
        Returns:
            best_score: The log-likelihood of the best path
            best_path: The sequence of state indices (1..N)
        """
        n_frames = features.shape[1]
        
        # delta[j, t]: max log prob reaching state j at time t
        # states indexed 0..n_states+1 (though only 1..N are emitting)
        delta = np.full((self.n_states + 1, n_frames), -np.inf)
        
        # psi[j, t]: the best predecessor state at t-1 for state j at t
        psi = np.zeros((self.n_states + 1, n_frames), dtype=int)
        
        emission_log_probs = self._compute_emission_probs(features)
            
        with np.errstate(divide='ignore'):
            log_A = np.log(self.transition_probs)

        # 1. Initialization (t=0)
        # Start(0) -> State j
        for j in range(1, self.n_states + 1):
            delta[j, 0] = log_A[self.start_idx, j] + emission_log_probs[j - 1, 0]
            psi[j, 0] = self.start_idx # Predecessor is START
            
        # 2. Recursion (t=1 to T-1)
        for t in range(1, n_frames):
            
            prev_deltas = delta[1:self.n_states + 1, t - 1]
            
            for j in range(1, self.n_states + 1):
                # Transitions from all emitting states i to state j
                trans_to_j = log_A[1:self.n_states + 1, j]
                
                scores = prev_deltas + trans_to_j
                
                best_idx = np.argmax(scores) # returns index 0..(N-1)
                best_val = scores[best_idx]
                
                delta[j, t] = best_val + emission_log_probs[j - 1, t]
                psi[j, t] = best_idx + 1 # Convert back to state index 1..N
                
        # 3. Termination
        # Transition to End state
        last_deltas = delta[1:self.n_states + 1, n_frames - 1]
        to_end_trans = log_A[1:self.n_states + 1, self.end_idx]
        
        end_scores = last_deltas + to_end_trans
        best_last_state_idx_rel = np.argmax(end_scores) # 0..(N-1)
        best_score = end_scores[best_last_state_idx_rel]
        
        # 4. Path Backtracking
        best_path = [0] * n_frames
        
        # Last emitting state
        curr_state = best_last_state_idx_rel + 1
        best_path[-1] = curr_state
        
        for t in range(n_frames - 2, -1, -1):
            curr_state = psi[curr_state, t + 1]
            best_path[t] = curr_state
            
        return best_score, best_path

class MultiModelHMM:
    def __init__(self, n_models: int, n_states: int, n_features: int, labels: Optional[List] = None):
        self.models = [HMM(n_states, n_features) for _ in range(n_models)]
        self.labels = labels if labels else [str(i) for i in range(n_models)]
        
    def train_all_models(self, training_data: List[Tuple[int, np.ndarray]], max_iterations: int = 30):
        # 1. Group data by label
        grouped_data = {i: [] for i in range(len(self.models))}
        for label_idx, feats in training_data:
            if 0 <= label_idx < len(self.models):
                grouped_data[label_idx].append(feats)
        
        # 2. Train models and collect convergence histories
        convergence_history = {}
        
        for i, model in enumerate(self.models):
            label = self.labels[i]
            data = grouped_data[i]
            if not data:
                logger.warning(f"No training data for model {label}, skipping.")
                convergence_history[label] = []
                continue
                
            logger.info(f"Training Model {label} with {len(data)} samples...")
            ll_history = model.train_single_model(data, max_iterations=max_iterations)
            convergence_history[label] = ll_history
        
        return convergence_history
            
    def recognize(self, features: np.ndarray) -> Tuple[int, float]:
        """
        Compute Viterbi score for all models and select maximum
        """
        best_score = -np.inf
        best_label_idx = -1
        
        for i, model in enumerate(self.models):
            if features.shape[0] != model.n_features:
                 features_T = features.T
            else:
                 features_T = features
            
            score, _ = model.viterbi_decode(features_T)
            
            if score > best_score:
                best_score = score
                best_label_idx = i
                
        return best_label_idx, best_score