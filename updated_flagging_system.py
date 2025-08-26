import pandas as pd
import numpy as np
from fuzzywuzzy import fuzz
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class EnhancedGroundTruthFlaggingSystem:
    def __init__(self, ground_truth_file, llm_comparison_file):
        """
        Args:
            ground_truth_file (str): Path to ground truth Excel file
            llm_comparison_file (str): Path to LLM comparison Excel file
        """
        self.ground_truth_file = ground_truth_file
        self.llm_comparison_file = llm_comparison_file
        self.target_columns = ['Category', 'Company', 'Brand','Form','Concentration','No of Jobs','Second Benefit','Colour','Duty','Suds','Pack Type','Basic Size','Pack Count','SUF','Promo Tag','Promo Type']
        self.models = ['GPT', 'Deepseek_v3', 'Deepseek_r1']
        self.fuzzy_threshold = 80
        
        # Load and align data
        self.load_data()
        self.align_skus()
        
    def load_data(self):
        """Load both Excel files"""
        print("Loading data files...")
        
        # Load ground truth
        self.gt_df = pd.read_excel(self.ground_truth_file)
        print(f"Ground Truth loaded: {self.gt_df.shape[0]} rows")
        
        # Load LLM comparison
        self.llm_df = pd.read_excel(self.llm_comparison_file)
        print(f"LLM Comparison loaded: {self.llm_df.shape[0]} rows")
        
        # Identify SKU columns
        self.identify_sku_columns()
        
    def identify_sku_columns(self):
        """Identify SKU columns in both dataframes"""
        # For ground truth
        gt_sku_candidates = [col for col in self.gt_df.columns 
                           if any(keyword in col.lower() for keyword in ['sku', 'item', 'product', 'query'])]
        self.gt_sku_col = gt_sku_candidates[0] if gt_sku_candidates else self.gt_df.columns[0]
        
        # For LLM comparison
        llm_sku_candidates = [col for col in self.llm_df.columns 
                            if any(keyword in col.lower() for keyword in ['sku', 'item', 'product', 'query'])]
        self.llm_sku_col = llm_sku_candidates[0] if llm_sku_candidates else self.llm_df.columns[0]
        
        print(f"Ground Truth SKU column: {self.gt_sku_col}")
        print(f"LLM Comparison SKU column: {self.llm_sku_col}")
        
    def align_skus(self):
        """Align SKUs between files"""
        print("\nAligning SKUs between files...")
        
        # Get SKUs and normalize
        gt_skus_original = self.gt_df[self.gt_sku_col].astype(str).str.strip()
        llm_skus_original = self.llm_df[self.llm_sku_col].astype(str).str.strip()
        
        gt_skus_lower = set(gt_skus_original.str.lower())
        llm_skus_lower = set(llm_skus_original.str.lower())
        
        # Find common SKUs
        common_skus_lower = gt_skus_lower.intersection(llm_skus_lower)
        
        print(f"Ground Truth SKUs: {len(gt_skus_lower)}")
        print(f"LLM Comparison SKUs: {len(llm_skus_lower)}")
        print(f"Common SKUs: {len(common_skus_lower)}")
        
        # Filter and align
        gt_mask = gt_skus_original.str.lower().isin(common_skus_lower)
        llm_mask = llm_skus_original.str.lower().isin(common_skus_lower)
        
        self.gt_aligned = self.gt_df[gt_mask].copy()
        self.llm_aligned = self.llm_df[llm_mask].copy()
        
        # Create normalized SKU columns for alignment
        self.gt_aligned['sku_normalized'] = self.gt_aligned[self.gt_sku_col].astype(str).str.strip().str.lower()
        self.llm_aligned['sku_normalized'] = self.llm_aligned[self.llm_sku_col].astype(str).str.strip().str.lower()
        
        # Sort by normalized SKU
        self.gt_aligned = self.gt_aligned.sort_values('sku_normalized').reset_index(drop=True)
        self.llm_aligned = self.llm_aligned.sort_values('sku_normalized').reset_index(drop=True)
        
        print(f"Aligned datasets: {len(self.gt_aligned)} rows each")
        
    def fuzzy_match(self, str1, str2):
        """Perform fuzzy string matching"""
        if pd.isna(str1) or pd.isna(str2):
            return False
        
        str1, str2 = str(str1).strip().lower(), str(str2).strip().lower()
        if str1 == str2:
            return True
            
        return fuzz.ratio(str1, str2) >= self.fuzzy_threshold
    
    def step1_model_agreement_analysis(self):
        """STEP 1: Analyze how models agree with each other (before ground truth comparison)"""
        print("\n=== STEP 1: MODEL AGREEMENT ANALYSIS ===")
        
        self.model_agreement_data = []
        
        for idx in range(len(self.llm_aligned)):
            sku = self.llm_aligned.iloc[idx][self.llm_sku_col]
            row_data = {'SKU': sku}
            
            for column in self.target_columns:
                # Get model values
                model_values = {}
                for model in self.models:
                    model_col = f'{model}_{column}'
                    if model_col in self.llm_aligned.columns:
                        model_values[model] = str(self.llm_aligned.iloc[idx].get(model_col, '')).strip().lower()
                    else:
                        model_values[model] = ''
                
                # Store model values
                for model in self.models:
                    row_data[f'{model}_{column}'] = model_values[model]
                
                # Calculate agreement
                unique_values = set(model_values.values())
                unique_values.discard('')  # Remove empty values
                
                # Count how many models agree on the most common value
                if unique_values:
                    value_counts = defaultdict(int)
                    for value in model_values.values():
                        if value:  # Only count non-empty values
                            value_counts[value] += 1
                    
                    max_agreement = max(value_counts.values()) if value_counts else 0
                    most_common_value = max(value_counts, key=value_counts.get) if value_counts else ''
                else:
                    max_agreement = 0
                    most_common_value = ''
                
                row_data[f'{column}_Agreement_Count'] = max_agreement
                row_data[f'{column}_Most_Common_Value'] = most_common_value
                
                # Categorize agreement level
                if max_agreement == 3:
                    agreement_level = '3_Models_Agree'
                elif max_agreement == 2:
                    agreement_level = '2_Models_Agree'
                elif max_agreement == 1:
                    agreement_level = '1_Model_Only'
                else:
                    agreement_level = 'No_Agreement'
                
                row_data[f'{column}_Agreement_Level'] = agreement_level
            
            self.model_agreement_data.append(row_data)
        
        self.model_agreement_df = pd.DataFrame(self.model_agreement_data)
        print(f"Model agreement analysis completed for {len(self.model_agreement_df)} SKUs")
        
        # Generate Step 1 statistics
        self.generate_step1_statistics()
        
    def generate_step1_statistics(self):
        """Generate statistics for Step 1: Model Agreement"""
        print("Generating Step 1 statistics...")
        
        self.step1_stats = {}
        
        # Overall agreement distribution across all columns
        agreement_distribution = {}
        for column in self.target_columns:
            agreement_col = f'{column}_Agreement_Level'
            if agreement_col in self.model_agreement_df.columns:
                column_dist = self.model_agreement_df[agreement_col].value_counts()
                agreement_distribution[column] = column_dist
        
        self.step1_stats['agreement_distribution'] = agreement_distribution
        
        # Summary statistics
        total_entries = len(self.model_agreement_df) * len(self.target_columns)
        overall_agreement = defaultdict(int)
        
        for column in self.target_columns:
            agreement_col = f'{column}_Agreement_Level'
            if agreement_col in self.model_agreement_df.columns:
                for level, count in self.model_agreement_df[agreement_col].value_counts().items():
                    overall_agreement[level] += count
        
        self.step1_stats['overall_agreement'] = dict(overall_agreement)
        
        # Print Step 1 summary
        print(f"\n=== STEP 1 SUMMARY: MODEL AGREEMENT ===")
        for level, count in overall_agreement.items():
            percentage = (count / total_entries) * 100
            print(f"{level}: {count} ({percentage:.1f}%)")
    
    def step2_ground_truth_reliability_analysis(self):
        """STEP 2: Analyze reliability of model agreements against ground truth"""
        print("\n=== STEP 2: GROUND TRUTH RELIABILITY ANALYSIS ===")
        
        self.reliability_data = []
        
        for idx in range(len(self.model_agreement_df)):
            sku = self.model_agreement_df.iloc[idx]['SKU']
            row_data = {'SKU': sku}
            
            for column in self.target_columns:
                # Get ground truth value
                gt_value = str(self.gt_aligned.iloc[idx].get(column, '')).strip().lower()
                row_data[f'GT_{column}'] = gt_value
                
                # Get model agreement info from Step 1
                agreement_count = self.model_agreement_df.iloc[idx].get(f'{column}_Agreement_Count', 0)
                agreement_level = self.model_agreement_df.iloc[idx].get(f'{column}_Agreement_Level', 'No_Agreement')
                most_common_value = self.model_agreement_df.iloc[idx].get(f'{column}_Most_Common_Value', '')
                
                # Store Step 1 info
                row_data[f'{column}_Agreement_Count'] = agreement_count
                row_data[f'{column}_Agreement_Level'] = agreement_level
                row_data[f'{column}_Most_Common_Value'] = most_common_value
                
                # Check if the most common model value matches ground truth
                is_reliable = self.fuzzy_match(gt_value, most_common_value) if most_common_value else False
                row_data[f'{column}_Is_Reliable'] = is_reliable
                
                # Create reliability category
                if agreement_count >= 2 and is_reliable:
                    reliability_category = 'Reliable'
                elif agreement_count >= 2 and not is_reliable:
                    reliability_category = 'Unreliable_High_Agreement'
                elif agreement_count == 1 and is_reliable:
                    reliability_category = 'Reliable_Low_Agreement'
                else:
                    reliability_category = 'Unreliable_Low_Agreement'
                
                row_data[f'{column}_Reliability_Category'] = reliability_category
                
                # Generate flags based on reliability
                if reliability_category == 'Reliable':
                    flag = 'Green'  # No manual check needed
                elif reliability_category == 'Reliable_Low_Agreement':
                    flag = 'Yellow'  # Low priority check
                else:
                    flag = 'Red'  # Manual check required
                
                row_data[f'{column}_Flag'] = flag
            
            # Calculate overall SKU-level metrics
            column_flags = [row_data[f'{col}_Flag'] for col in self.target_columns]
            red_count = column_flags.count('Red')
            yellow_count = column_flags.count('Yellow')
            green_count = column_flags.count('Green')
            
            row_data['SKU_Red_Count'] = red_count
            row_data['SKU_Yellow_Count'] = yellow_count
            row_data['SKU_Green_Count'] = green_count
            row_data['SKU_Total_Corrections_Needed'] = red_count + yellow_count
            
            # Overall SKU flag
            if red_count > 0:
                row_data['SKU_Overall_Flag'] = 'Red'
            elif yellow_count > 0:
                row_data['SKU_Overall_Flag'] = 'Yellow'
            else:
                row_data['SKU_Overall_Flag'] = 'Green'
            
            self.reliability_data.append(row_data)
        
        self.reliability_df = pd.DataFrame(self.reliability_data)
        print(f"Ground truth reliability analysis completed for {len(self.reliability_df)} SKUs")
        
        # Generate Step 2 statistics
        self.generate_step2_statistics()
        
        # Calculate additional model performance metrics
        self.calculate_model_performance_metrics()
    
    def generate_step2_statistics(self):
        """Generate statistics for Step 2: Reliability Analysis"""
        print("Generating Step 2 statistics...")
        
        self.step2_stats = {}
        
        # Reliability analysis by agreement level and column
        reliability_breakdown = {}
        for column in self.target_columns:
            column_data = {}
            
            # Get all rows for this column
            column_df = self.reliability_df[['SKU', f'{column}_Agreement_Level', f'{column}_Is_Reliable']].copy()
            
            # Group by agreement level
            for agreement_level in ['3_Models_Agree', '2_Models_Agree', '1_Model_Only', 'No_Agreement']:
                level_data = column_df[column_df[f'{column}_Agreement_Level'] == agreement_level]
                if len(level_data) > 0:
                    reliable_count = level_data[f'{column}_Is_Reliable'].sum()
                    unreliable_count = len(level_data) - reliable_count
                    total_count = len(level_data)
                    
                    column_data[agreement_level] = {
                        'total': total_count,
                        'reliable': reliable_count,
                        'unreliable': unreliable_count,
                        'reliability_percentage': (reliable_count / total_count * 100) if total_count > 0 else 0
                    }
                else:
                    column_data[agreement_level] = {
                        'total': 0,
                        'reliable': 0,
                        'unreliable': 0,
                        'reliability_percentage': 0
                    }
            
            reliability_breakdown[column] = column_data
        
        self.step2_stats['reliability_breakdown'] = reliability_breakdown
        
        # Manual validation requirements per column
        manual_validation_requirements = {}
        for column in self.target_columns:
            flag_col = f'{column}_Flag'
            flag_dist = self.reliability_df[flag_col].value_counts()
            
            total = len(self.reliability_df)
            red_count = flag_dist.get('Red', 0)
            yellow_count = flag_dist.get('Yellow', 0)
            green_count = flag_dist.get('Green', 0)
            
            manual_validation_requirements[column] = {
                'total_skus': total,
                'manual_required': red_count,
                'low_priority_check': yellow_count,
                'no_check_needed': green_count,
                'manual_validation_percentage': (red_count / total * 100) if total > 0 else 0,
                'automation_success_rate': (green_count / total * 100) if total > 0 else 0
            }
        
        self.step2_stats['manual_validation_requirements'] = manual_validation_requirements
        
        # SKU-level correction analysis
        sku_correction_stats = {
            'total_skus': len(self.reliability_df),
            'corrections_per_sku': self.reliability_df['SKU_Total_Corrections_Needed'].describe().to_dict(),
            'sku_correction_distribution': self.reliability_df['SKU_Total_Corrections_Needed'].value_counts().sort_index().to_dict(),
            'overall_sku_flags': self.reliability_df['SKU_Overall_Flag'].value_counts().to_dict()
        }
        
        self.step2_stats['sku_correction_stats'] = sku_correction_stats
        
        # Print Step 2 summary
        print(f"\n=== STEP 2 SUMMARY: RELIABILITY ANALYSIS ===")
        print(f"Total SKUs analyzed: {len(self.reliability_df)}")
        
        # Overall manual validation summary
        total_entries = len(self.reliability_df) * len(self.target_columns)
        all_flags = []
        for column in self.target_columns:
            all_flags.extend(self.reliability_df[f'{column}_Flag'].tolist())
        
        red_total = all_flags.count('Red')
        yellow_total = all_flags.count('Yellow')
        green_total = all_flags.count('Green')
        
        print(f"Manual validation required: {red_total}/{total_entries} ({red_total/total_entries*100:.1f}%)")
        print(f"Low priority checks: {yellow_total}/{total_entries} ({yellow_total/total_entries*100:.1f}%)")
        print(f"No checks needed: {green_total}/{total_entries} ({green_total/total_entries*100:.1f}%)")
    
    def calculate_model_performance_metrics(self):
        """Calculate additional model performance metrics for new charts"""
        print("\nCalculating model performance metrics...")
        
        # Initialize tracking dictionaries
        model_partial_agreement_performance = {model: {'correct': 0, 'total': 0} for model in self.models}
        model_overall_gt_alignment = {model: {'correct': 0, 'total': 0} for model in self.models}
        
        # NEW: For pairwise model analysis
        # 1. All 3 models agreement reliability
        self.all_models_agreement_reliability = {'correct': 0, 'total': 0, 'percentage': 0}
        
        # 2. Pairwise model agreement reliability (for the 3 possible pairs)
        self.pairwise_model_reliability = {}
        for i, model1 in enumerate(self.models):
            for model2 in self.models[i+1:]:
                pair_key = f"{model1}+{model2}"
                self.pairwise_model_reliability[pair_key] = {'correct': 0, 'total': 0, 'percentage': 0}
        
        # Analyze each SKU and column
        for idx in range(len(self.reliability_df)):
            for column in self.target_columns:
                # Get ground truth value
                gt_value = str(self.gt_aligned.iloc[idx].get(column, '')).strip().lower()
                agreement_level = self.model_agreement_df.iloc[idx].get(f'{column}_Agreement_Level', 'No_Agreement')
                most_common_value = self.model_agreement_df.iloc[idx].get(f'{column}_Most_Common_Value', '')
                
                if not gt_value:  # Skip empty ground truth values
                    continue
                
                # Get individual model values
                model_values = {}
                for model in self.models:
                    model_value = self.model_agreement_df.iloc[idx].get(f'{model}_{column}', '').strip().lower()
                    model_values[model] = model_value
                
                # NEW: Analyze 3-model agreement reliability
                if agreement_level == '3_Models_Agree':
                    self.all_models_agreement_reliability['total'] += 1
                    if self.fuzzy_match(gt_value, most_common_value):
                        self.all_models_agreement_reliability['correct'] += 1
                
                # NEW: Analyze pairwise model agreement reliability - FIXED LOGIC
                if agreement_level == '2_Models_Agree':
                    # Find which 2 models are agreeing - fix the detection logic
                    agreeing_models = []
                    for model in self.models:
                        model_val = model_values[model]
                        # Check if this model's value matches the most common value (case-insensitive)
                        if model_val and model_val.lower() == most_common_value.lower():
                            agreeing_models.append(model)
                    
                    if len(agreeing_models) >= 2:  # At least 2 models agree
                        # Take first 2 agreeing models and create pair key
                        pair_models = sorted(agreeing_models[:2])  # Ensure consistent ordering
                        pair_key = "+".join(pair_models)
                        
                        if pair_key in self.pairwise_model_reliability:
                            self.pairwise_model_reliability[pair_key]['total'] += 1
                            if self.fuzzy_match(gt_value, most_common_value):
                                self.pairwise_model_reliability[pair_key]['correct'] += 1
                        else:
                            # If pair_key doesn't exist, create it dynamically
                            self.pairwise_model_reliability[pair_key] = {
                                'correct': 1 if self.fuzzy_match(gt_value, most_common_value) else 0,
                                'total': 1,
                                'percentage': 0
                            }
                
                # Original logic for individual model performance
                for model in self.models:
                    model_value = model_values[model]
                    
                    if model_value:  # Only consider non-empty model predictions
                        # Overall alignment with ground truth (for Chart 2)
                        model_overall_gt_alignment[model]['total'] += 1
                        if self.fuzzy_match(gt_value, model_value):
                            model_overall_gt_alignment[model]['correct'] += 1
                        
                        # Partial agreement performance (for Chart 1) - only when 1 or 2 models agree
                        if agreement_level in ['1_Model_Only', '2_Models_Agree']:
                            model_partial_agreement_performance[model]['total'] += 1
                            if self.fuzzy_match(gt_value, model_value):
                                model_partial_agreement_performance[model]['correct'] += 1
        
        # Calculate percentages
        self.model_performance_stats = {
            'partial_agreement_performance': {},
            'overall_gt_alignment': {}
        }
        
        # For partial agreement performance (1-2 model agreement scenarios)
        for model in self.models:
            total = model_partial_agreement_performance[model]['total']
            correct = model_partial_agreement_performance[model]['correct']
            percentage = (correct / total * 100) if total > 0 else 0
            
            self.model_performance_stats['partial_agreement_performance'][model] = {
                'correct': correct,
                'total': total,
                'percentage': percentage
            }
        
        # For overall ground truth alignment
        for model in self.models:
            total = model_overall_gt_alignment[model]['total']
            correct = model_overall_gt_alignment[model]['correct']
            percentage = (correct / total * 100) if total > 0 else 0
            
            self.model_performance_stats['overall_gt_alignment'][model] = {
                'correct': correct,
                'total': total,
                'percentage': percentage
            }
        
        # Calculate percentages for new analyses
        # 1. All models agreement reliability percentage
        if self.all_models_agreement_reliability['total'] > 0:
            self.all_models_agreement_reliability['percentage'] = (
                self.all_models_agreement_reliability['correct'] / 
                self.all_models_agreement_reliability['total'] * 100
            )
        
        # 2. Pairwise model agreement reliability percentages
        for pair_key in self.pairwise_model_reliability:
            total = self.pairwise_model_reliability[pair_key]['total']
            correct = self.pairwise_model_reliability[pair_key]['correct']
            self.pairwise_model_reliability[pair_key]['percentage'] = (
                (correct / total * 100) if total > 0 else 0
            )
        
        # NEW: Calculate individual model strength ranking when participating in 2-model agreements
        self.individual_model_strength = {}
        for model in self.models:
            model_in_pairs = {'correct': 0, 'total': 0, 'percentage': 0}
            
            # Count appearances in all pairwise agreements
            for pair_key, pair_stats in self.pairwise_model_reliability.items():
                if model in pair_key.split('+'):
                    model_in_pairs['correct'] += pair_stats['correct']
                    model_in_pairs['total'] += pair_stats['total']
            
            if model_in_pairs['total'] > 0:
                model_in_pairs['percentage'] = (model_in_pairs['correct'] / model_in_pairs['total'] * 100)
            
            self.individual_model_strength[model] = model_in_pairs
        
        # Print summary
        print("\n=== MODEL PERFORMANCE SUMMARY ===")
        print("\nModel Reliability in Partial Agreement Scenarios (1-2 models agree):")
        for model, stats in self.model_performance_stats['partial_agreement_performance'].items():
            print(f"{model}: {stats['correct']}/{stats['total']} ({stats['percentage']:.1f}%)")
        
        print("\nOverall Model Alignment with Ground Truth:")
        for model, stats in self.model_performance_stats['overall_gt_alignment'].items():
            print(f"{model}: {stats['correct']}/{stats['total']} ({stats['percentage']:.1f}%)")
        
        # NEW: Print new analyses requested by team lead
        print("\n=== NEW PAIRWISE MODEL ANALYSIS ===")
        print(f"\n3-Model Agreement Reliability: {self.all_models_agreement_reliability['correct']}/{self.all_models_agreement_reliability['total']} ({self.all_models_agreement_reliability['percentage']:.1f}%)")
        
        print("\nPairwise Model Agreement Reliability:")
        for pair_key, stats in self.pairwise_model_reliability.items():
            models_in_pair = pair_key.replace('+', ' + ')
            print(f"{models_in_pair}: {stats['correct']}/{stats['total']} ({stats['percentage']:.1f}%)")
        
        print("\nIndividual Model Strength in 2-Model Agreements:")
        for model, stats in sorted(self.individual_model_strength.items(), key=lambda x: x[1]['percentage'], reverse=True):
            print(f"{model}: {stats['correct']}/{stats['total']} ({stats['percentage']:.1f}%)")
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualizations following specifications"""
        print("\nCreating comprehensive visualizations...")
        
        # Set style
        plt.style.use('default')
        
        # Create figure with multiple subplots (4x3 grid for 12 charts)
        fig = plt.figure(figsize=(24, 24))
        
        # Define colors
        colors_agreement = {'3_Models_Agree': '#2ecc71', '2_Models_Agree': '#f39c12', 
                           '1_Model_Only': '#e74c3c', 'No_Agreement': '#95a5a6'}
        colors_flag = {'Green': '#2ecc71', 'Yellow': '#f39c12', 'Red': '#e74c3c'}
        
        # 1. Overall Model Agreement Distribution (Step 1)
        ax1 = plt.subplot(4, 3, 1)
        overall_agreement = self.step1_stats['overall_agreement']
        bars1 = ax1.bar(overall_agreement.keys(), overall_agreement.values(), 
                       color=[colors_agreement.get(k, '#95a5a6') for k in overall_agreement.keys()])
        ax1.set_title('Step 1: Overall Model Agreement Distribution', fontweight='bold', fontsize=12)
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom')
        
        # 2. Column-wise Agreement Analysis
        ax2 = plt.subplot(4, 3, 2)
        agreement_data = []
        for column in self.target_columns:
            if column in self.step1_stats['agreement_distribution']:
                col_dist = self.step1_stats['agreement_distribution'][column]
                agreement_data.append([
                    col_dist.get('3_Models_Agree', 0),
                    col_dist.get('2_Models_Agree', 0),
                    col_dist.get('1_Model_Only', 0),
                    col_dist.get('No_Agreement', 0)
                ])
        
        agreement_df = pd.DataFrame(agreement_data, 
                                  columns=['3 Models Agree', '2 Models Agree', '1 Model Only', 'No Agreement'],
                                  index=self.target_columns)
        agreement_df.plot(kind='bar', stacked=True, ax=ax2, 
                         color=['#2ecc71', '#f39c12', '#e74c3c', '#95a5a6'])
        ax2.set_title('Step 1: Model Agreement by Column', fontweight='bold', fontsize=12)
        ax2.set_ylabel('Count')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Reliability Analysis Heatmap
        ax3 = plt.subplot(4, 3, 3)
        reliability_matrix = []
        agreement_levels = ['3_Models_Agree', '2_Models_Agree', '1_Model_Only', 'No_Agreement']
        
        for column in self.target_columns:
            row = []
            for level in agreement_levels:
                if column in self.step2_stats['reliability_breakdown']:
                    reliability_pct = self.step2_stats['reliability_breakdown'][column][level]['reliability_percentage']
                    row.append(reliability_pct)
                else:
                    row.append(0)
            reliability_matrix.append(row)
        
        reliability_df = pd.DataFrame(reliability_matrix, 
                                     columns=agreement_levels, 
                                     index=self.target_columns)
        
        im = ax3.imshow(reliability_df.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
        ax3.set_xticks(range(len(agreement_levels)))
        ax3.set_xticklabels(agreement_levels, rotation=45)
        ax3.set_yticks(range(len(self.target_columns)))
        ax3.set_yticklabels(self.target_columns)
        ax3.set_title('Step 2: Reliability % by Agreement Level', fontweight='bold', fontsize=12)
        
        # Add text annotations
        for i in range(len(self.target_columns)):
            for j in range(len(agreement_levels)):
                text = ax3.text(j, i, f'{reliability_df.iloc[i, j]:.0f}%', 
                               ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax3, label='Reliability %')
        
        # 4. Manual Validation Requirements by Column
        ax4 = plt.subplot(4, 3, 4)
        manual_val_data = []
        for column in self.target_columns:
            col_stats = self.step2_stats['manual_validation_requirements'][column]
            manual_val_data.append([
                col_stats['no_check_needed'],
                col_stats['low_priority_check'],
                col_stats['manual_required']
            ])
        
        manual_val_df = pd.DataFrame(manual_val_data,
                                   columns=['Green (No Check)', 'Yellow (Low Priority)', 'Red (Manual Required)'],
                                   index=self.target_columns)
        manual_val_df.plot(kind='bar', stacked=True, ax=ax4,
                          color=['#2ecc71', '#f39c12', '#e74c3c'])
        ax4.set_title('Manual Validation Requirements by Column', fontweight='bold', fontsize=12)
        ax4.set_ylabel('Number of SKUs')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.tick_params(axis='x', rotation=45)
        
        # 5. Column Automation Success Rates
        ax5 = plt.subplot(4, 3, 5)
        automation_rates = []
        columns_list = []
        for column in self.target_columns:
            col_stats = self.step2_stats['manual_validation_requirements'][column]
            automation_rates.append(col_stats['automation_success_rate'])
            columns_list.append(column)
        
        bars5 = ax5.bar(range(len(columns_list)), automation_rates, color='#2ecc71')
        ax5.set_title('Automation Success Rate by Column', fontweight='bold', fontsize=12)
        ax5.set_ylabel('Automation Success Rate (%)')
        ax5.set_xticks(range(len(columns_list)))
        ax5.set_xticklabels(columns_list, rotation=45)
        ax5.set_ylim(0, 100)
        
        # Add value labels
        for i, bar in enumerate(bars5):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
        
        # 6. SKU-Level Corrections Distribution
        ax6 = plt.subplot(4, 3, 6)
        correction_dist = self.step2_stats['sku_correction_stats']['sku_correction_distribution']
        bars6 = ax6.bar(correction_dist.keys(), correction_dist.values(), color='#3498db')
        ax6.set_title('SKU-Level Corrections Distribution', fontweight='bold', fontsize=12)
        ax6.set_xlabel('Number of Corrections Needed per SKU')
        ax6.set_ylabel('Number of SKUs')
        
        # Add value labels
        for bar in bars6:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom')
        
        # 7. Overall System Performance
        ax7 = plt.subplot(4, 3, 7)
        sku_flags = self.step2_stats['sku_correction_stats']['overall_sku_flags']
        wedges, texts, autotexts = ax7.pie(sku_flags.values(), labels=sku_flags.keys(), autopct='%1.1f%%',
                                          colors=[colors_flag.get(flag, '#95a5a6') for flag in sku_flags.keys()])
        ax7.set_title('Overall SKU Flag Distribution', fontweight='bold', fontsize=12)
        
        # 8. Overall Model Alignment with Ground Truth
        ax8 = plt.subplot(4, 3, 8)
        overall_alignment_data = self.model_performance_stats['overall_gt_alignment']
        models = list(overall_alignment_data.keys())
        percentages = [overall_alignment_data[model]['percentage'] for model in models]
        
        # Use distinct colors for each model
        model_colors = {'GPT': '#e74c3c', 'Deepseek_v3': '#3498db', 'Deepseek_r1': '#9b59b6'}
        colors = [model_colors.get(model, '#95a5a6') for model in models]
        
        bars8 = ax8.bar(models, percentages, color=colors)
        ax8.set_title('Overall Model Alignment with Ground Truth', fontweight='bold', fontsize=12)
        ax8.set_ylabel('Overall Accuracy (%)')
        ax8.set_ylim(0, 100)
        
        # Add value labels and count labels
        for i, (model, bar) in enumerate(zip(models, bars8)):
            height = bar.get_height()
            stats = overall_alignment_data[model]
            ax8.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            ax8.text(bar.get_x() + bar.get_width()/2., height/2,
                     f'{stats["correct"]}/{stats["total"]}', ha='center', va='center', 
                     color='white', fontweight='bold', fontsize=10)
        
        # 9. Model Reliability in Partial Agreement Scenarios (1-2 model agreement)
        ax9 = plt.subplot(4, 3, 9)
        partial_agreement_data = self.model_performance_stats['partial_agreement_performance']
        models = list(partial_agreement_data.keys())
        percentages = [partial_agreement_data[model]['percentage'] for model in models]
        
        bars9 = ax9.bar(models, percentages, color=colors)
        ax9.set_title('Model Reliability: Partial Agreement Scenarios', fontweight='bold', fontsize=12)
        ax9.set_ylabel('Accuracy with Ground Truth (%)')
        ax9.set_ylim(0, 100)
        
        # Add value labels and count labels
        for i, (model, bar) in enumerate(zip(models, bars9)):
            height = bar.get_height()
            stats = partial_agreement_data[model]
            ax9.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            ax9.text(bar.get_x() + bar.get_width()/2., height/2,
                     f'{stats["correct"]}/{stats["total"]}', ha='center', va='center', 
                     color='white', fontweight='bold', fontsize=10)
        
        # 10. 3-Model Agreement Reliability (Team Lead Request #1)
        ax10 = plt.subplot(4, 3, 10)
        all_models_data = self.all_models_agreement_reliability
        
        # Create a single bar showing the 3-model agreement reliability
        bar10 = ax10.bar(['All 3 Models Agree'], [all_models_data['percentage']], color='#27ae60', width=0.5)
        ax10.set_title('3-Model Agreement Reliability', fontweight='bold', fontsize=12)
        ax10.set_ylabel('Accuracy with Ground Truth (%)')
        ax10.set_ylim(0, 100)
        
        # Add value labels
        height = bar10[0].get_height()
        ax10.text(bar10[0].get_x() + bar10[0].get_width()/2., height + 1,
                 f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
        ax10.text(bar10[0].get_x() + bar10[0].get_width()/2., height/2,
                 f'{all_models_data["correct"]}/{all_models_data["total"]}', ha='center', va='center', 
                 color='white', fontweight='bold', fontsize=11)
        
        # 11. Pairwise Model Agreement Reliability (Team Lead Request #2)
        ax11 = plt.subplot(4, 3, 11)
        pair_names = []
        pair_percentages = []
        
        # Get the 3 possible pairs and their reliability
        for pair_key, stats in self.pairwise_model_reliability.items():
            pair_display_name = pair_key.replace('+', ' + ')
            pair_names.append(pair_display_name)
            pair_percentages.append(stats['percentage'])
        
        # Use different colors for each pair
        pair_colors = ['#e67e22', '#8e44ad', '#16a085']
        bars11 = ax11.bar(pair_names, pair_percentages, color=pair_colors[:len(pair_names)])
        ax11.set_title('Pairwise Model Agreement Reliability', fontweight='bold', fontsize=12)
        ax11.set_ylabel('Accuracy with Ground Truth (%)')
        ax11.set_ylim(0, 100)
        ax11.tick_params(axis='x', rotation=15)
        
        # Add value labels
        for i, (bar, pair_key) in enumerate(zip(bars11, self.pairwise_model_reliability.keys())):
            height = bar.get_height()
            stats = self.pairwise_model_reliability[pair_key]
            ax11.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            ax11.text(bar.get_x() + bar.get_width()/2., height/2,
                     f'{stats["correct"]}/{stats["total"]}', ha='center', va='center', 
                     color='white', fontweight='bold', fontsize=9)
        
        # 12. Individual Model Strength Ranking (Team Lead Request #3)
        ax12 = plt.subplot(4, 3, 12)
        
        # Sort models by their strength in 2-model agreements
        sorted_models = sorted(self.individual_model_strength.items(), key=lambda x: x[1]['percentage'], reverse=True)
        model_names = [model for model, _ in sorted_models]
        model_percentages = [stats['percentage'] for _, stats in sorted_models]
        
        # Use model-specific colors
        model_strength_colors = [model_colors.get(model, '#95a5a6') for model in model_names]
        bars12 = ax12.bar(model_names, model_percentages, color=model_strength_colors)
        ax12.set_title('Individual Model Strength Ranking', fontweight='bold', fontsize=12)
        ax12.set_ylabel('Reliability in 2-Model Agreements (%)')
        ax12.set_ylim(0, 100)
        
        # Add value labels and ranking
        for i, (model, bar) in enumerate(zip(model_names, bars12)):
            height = bar.get_height()
            stats = self.individual_model_strength[model]
            ax12.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            ax12.text(bar.get_x() + bar.get_width()/2., height/2,
                     f'#{i+1}\n{stats["correct"]}/{stats["total"]}', ha='center', va='center', 
                     color='white', fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('enhanced_flagging_system_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def export_comprehensive_results(self, output_file='enhanced_flagging_results.xlsx'):
        """Export all results to Excel with detailed sheets"""
        print(f"\nExporting comprehensive results to {output_file}...")
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # 1. Executive Summary
            exec_summary = []
            exec_summary.append(['=== ENHANCED FLAGGING SYSTEM EXECUTIVE SUMMARY ===', ''])
            exec_summary.append(['', ''])
            
            # Overall statistics
            total_skus = len(self.reliability_df)
            total_entries = total_skus * len(self.target_columns)
            
            exec_summary.append(['OVERALL SYSTEM PERFORMANCE', ''])
            exec_summary.append(['Total SKUs Analyzed', total_skus])
            exec_summary.append(['Total Column Entries', total_entries])
            
            # Calculate overall flags
            all_flags = []
            for column in self.target_columns:
                all_flags.extend(self.reliability_df[f'{column}_Flag'].tolist())
            
            green_total = all_flags.count('Green')
            yellow_total = all_flags.count('Yellow')
            red_total = all_flags.count('Red')
            
            exec_summary.append(['', ''])
            exec_summary.append(['GREEN (No Manual Check Needed)', f'{green_total} ({green_total/total_entries*100:.1f}%)'])
            exec_summary.append(['YELLOW (Low Priority Check)', f'{yellow_total} ({yellow_total/total_entries*100:.1f}%)'])
            exec_summary.append(['RED (Manual Check Required)', f'{red_total} ({red_total/total_entries*100:.1f}%)'])
            exec_summary.append(['', ''])
            exec_summary.append(['AUTOMATION SUCCESS RATE', f'{green_total/total_entries*100:.1f}%'])
            exec_summary.append(['MANUAL VALIDATION REQUIRED', f'{red_total/total_entries*100:.1f}%'])
            
            # SKU-level summary
            exec_summary.append(['', ''])
            exec_summary.append(['SKU-LEVEL CORRECTIONS ANALYSIS', ''])
            sku_stats = self.step2_stats['sku_correction_stats']
            exec_summary.append(['Average Corrections per SKU', f"{sku_stats['corrections_per_sku']['mean']:.1f}"])
            exec_summary.append(['Max Corrections in a Single SKU', f"{int(sku_stats['corrections_per_sku']['max'])}"])
            exec_summary.append(['SKUs Needing No Corrections', f"{sku_stats['sku_correction_distribution'].get(0, 0)}"])
            
            # Column recommendations
            exec_summary.append(['', ''])
            exec_summary.append(['COLUMN AUTOMATION RECOMMENDATIONS', ''])
            
            # Find best and worst performing columns
            automation_rates = []
            for column in self.target_columns:
                col_stats = self.step2_stats['manual_validation_requirements'][column]
                automation_rates.append((column, col_stats['automation_success_rate']))
            
            automation_rates.sort(key=lambda x: x[1], reverse=True)
            
            exec_summary.append(['BEST PERFORMING COLUMNS (>90% Automation)', ''])
            for col, rate in automation_rates:
                if rate > 90:
                    exec_summary.append([f'  {col}', f'{rate:.1f}%'])
            
            exec_summary.append(['', ''])
            exec_summary.append(['WORST PERFORMING COLUMNS (<70% Automation)', ''])
            for col, rate in automation_rates:
                if rate < 70:
                    exec_summary.append([f'  {col}', f'{rate:.1f}% - NEEDS ATTENTION'])
            
            # NEW: Add team lead's requested analysis to summary
            exec_summary.append(['', ''])
            exec_summary.append(['=== PAIRWISE MODEL ANALYSIS (TEAM LEAD REQUESTS) ===', ''])
            exec_summary.append(['', ''])
            exec_summary.append([f'3-Model Agreement Reliability', f"{self.all_models_agreement_reliability['percentage']:.1f}% ({self.all_models_agreement_reliability['correct']}/{self.all_models_agreement_reliability['total']})"])
            exec_summary.append(['', ''])
            exec_summary.append(['PAIRWISE MODEL RELIABILITIES', ''])
            for pair_key, stats in self.pairwise_model_reliability.items():
                pair_display = pair_key.replace('+', ' + ')
                exec_summary.append([f'  {pair_display}', f"{stats['percentage']:.1f}% ({stats['correct']}/{stats['total']})"])
            exec_summary.append(['', ''])
            exec_summary.append(['MODEL STRENGTH RANKING (2-Model Agreements)', ''])
            sorted_models = sorted(self.individual_model_strength.items(), key=lambda x: x[1]['percentage'], reverse=True)
            for i, (model, stats) in enumerate(sorted_models):
                exec_summary.append([f'  #{i+1} {model}', f"{stats['percentage']:.1f}% ({stats['correct']}/{stats['total']})"])
            
            exec_summary_df = pd.DataFrame(exec_summary, columns=['Metric', 'Value'])
            exec_summary_df.to_excel(writer, sheet_name='Executive_Summary', index=False)
            
            # 2. Step 1 Results: Model Agreement Analysis
            step1_detailed = []
            step1_detailed.append(['=== STEP 1: MODEL AGREEMENT ANALYSIS ===', ''])
            step1_detailed.append(['', ''])
            
            # Overall agreement statistics
            step1_detailed.append(['OVERALL MODEL AGREEMENT DISTRIBUTION', ''])
            for level, count in self.step1_stats['overall_agreement'].items():
                percentage = (count / total_entries) * 100
                step1_detailed.append([level, f'{count} ({percentage:.1f}%)'])
            
            step1_detailed.append(['', ''])
            step1_detailed.append(['COLUMN-WISE AGREEMENT BREAKDOWN', ''])
            
            for column in self.target_columns:
                step1_detailed.append([f'{column} Column:', ''])
                if column in self.step1_stats['agreement_distribution']:
                    col_dist = self.step1_stats['agreement_distribution'][column]
                    for level, count in col_dist.items():
                        step1_detailed.append([f'  {level}', count])
                step1_detailed.append(['', ''])
            
            step1_df = pd.DataFrame(step1_detailed, columns=['Category', 'Count'])
            step1_df.to_excel(writer, sheet_name='Step1_Model_Agreement', index=False)
            
            # 3. Step 2 Results: Reliability Analysis
            step2_detailed = []
            step2_detailed.append(['=== STEP 2: GROUND TRUTH RELIABILITY ANALYSIS ===', ''])
            step2_detailed.append(['', ''])
            
            # Reliability breakdown by column and agreement level
            for column in self.target_columns:
                step2_detailed.append([f'{column} RELIABILITY BREAKDOWN', ''])
                col_reliability = self.step2_stats['reliability_breakdown'][column]
                
                for level in ['3_Models_Agree', '2_Models_Agree', '1_Model_Only', 'No_Agreement']:
                    level_data = col_reliability[level]
                    if level_data['total'] > 0:
                        step2_detailed.append([f'  {level}:', ''])
                        step2_detailed.append([f'    Total Cases', level_data['total']])
                        step2_detailed.append([f'    Reliable (Match GT)', level_data['reliable']])
                        step2_detailed.append([f'    Unreliable (No Match GT)', level_data['unreliable']])
                        step2_detailed.append([f'    Reliability %', f"{level_data['reliability_percentage']:.1f}%"])
                        step2_detailed.append(['', ''])
                
                # Manual validation requirements for this column
                col_manual_stats = self.step2_stats['manual_validation_requirements'][column]
                step2_detailed.append([f'  MANUAL VALIDATION REQUIREMENTS:', ''])
                step2_detailed.append([f'    Manual Required (Red)', f"{col_manual_stats['manual_required']} ({col_manual_stats['manual_validation_percentage']:.1f}%)"])
                step2_detailed.append([f'    Low Priority (Yellow)', col_manual_stats['low_priority_check']])
                step2_detailed.append([f'    No Check Needed (Green)', col_manual_stats['no_check_needed']])
                step2_detailed.append([f'    Automation Success Rate', f"{col_manual_stats['automation_success_rate']:.1f}%"])
                step2_detailed.append(['', ''])
                step2_detailed.append(['', ''])
            
            step2_df = pd.DataFrame(step2_detailed, columns=['Analysis', 'Value'])
            step2_df.to_excel(writer, sheet_name='Step2_Reliability_Analysis', index=False)
            
            # 4. Detailed Flagging Results (Main Output)
            self.reliability_df.to_excel(writer, sheet_name='Detailed_Flagging_Results', index=False)
            
            # 5. SKU-Level Analysis
            sku_analysis = []
            sku_analysis.append(['=== SKU-LEVEL CORRECTION ANALYSIS ===', ''])
            sku_analysis.append(['', ''])
            
            # SKU correction statistics
            sku_stats = self.step2_stats['sku_correction_stats']
            sku_analysis.append(['SKU CORRECTION STATISTICS', ''])
            sku_analysis.append(['Total SKUs', sku_stats['total_skus']])
            sku_analysis.append(['Mean Corrections per SKU', f"{sku_stats['corrections_per_sku']['mean']:.2f}"])
            sku_analysis.append(['Median Corrections per SKU', f"{sku_stats['corrections_per_sku']['50%']:.1f}"])
            sku_analysis.append(['Max Corrections in Single SKU', f"{int(sku_stats['corrections_per_sku']['max'])}"])
            sku_analysis.append(['Min Corrections', f"{int(sku_stats['corrections_per_sku']['min'])}"])
            
            sku_analysis.append(['', ''])
            sku_analysis.append(['SKU CORRECTION DISTRIBUTION', ''])
            for corrections, count in sku_stats['sku_correction_distribution'].items():
                percentage = (count / sku_stats['total_skus']) * 100
                sku_analysis.append([f'{corrections} corrections needed', f'{count} SKUs ({percentage:.1f}%)'])
            
            sku_analysis.append(['', ''])
            sku_analysis.append(['OVERALL SKU FLAG DISTRIBUTION', ''])
            for flag, count in sku_stats['overall_sku_flags'].items():
                percentage = (count / sku_stats['total_skus']) * 100
                sku_analysis.append([f'{flag} SKUs', f'{count} ({percentage:.1f}%)'])
            
            sku_analysis_df = pd.DataFrame(sku_analysis, columns=['Metric', 'Value'])
            sku_analysis_df.to_excel(writer, sheet_name='SKU_Level_Analysis', index=False)
            
            # 6. Column Performance Ranking
            column_performance = []
            column_performance.append(['COLUMN PERFORMANCE RANKING', '', '', '', ''])
            column_performance.append(['Column', 'Automation Success %', 'Manual Validation %', 'Avg Reliability Score', 'Recommendation'])
            
            column_rankings = []
            for column in self.target_columns:
                col_stats = self.step2_stats['manual_validation_requirements'][column]
                automation_rate = col_stats['automation_success_rate']
                manual_rate = col_stats['manual_validation_percentage']
                
                # Calculate average reliability score across agreement levels
                col_reliability = self.step2_stats['reliability_breakdown'][column]
                weighted_reliability = 0
                total_cases = 0
                for level in ['3_Models_Agree', '2_Models_Agree', '1_Model_Only']:
                    level_data = col_reliability[level]
                    if level_data['total'] > 0:
                        weight = 3 if level == '3_Models_Agree' else (2 if level == '2_Models_Agree' else 1)
                        weighted_reliability += level_data['reliability_percentage'] * level_data['total'] * weight
                        total_cases += level_data['total'] * weight
                
                avg_reliability = weighted_reliability / total_cases if total_cases > 0 else 0
                
                # Generate recommendation
                if automation_rate >= 95:
                    recommendation = "EXCELLENT - Can be fully automated"
                elif automation_rate >= 85:
                    recommendation = "GOOD - Minimal manual validation needed"
                elif automation_rate >= 70:
                    recommendation = "MODERATE - Regular manual validation required"
                else:
                    recommendation = "POOR - Needs significant manual validation"
                
                column_rankings.append((column, automation_rate, manual_rate, avg_reliability, recommendation))
            
            # Sort by automation success rate (descending)
            column_rankings.sort(key=lambda x: x[1], reverse=True)
            
            for col, auto_rate, manual_rate, avg_rel, rec in column_rankings:
                column_performance.append([col, f'{auto_rate:.1f}%', f'{manual_rate:.1f}%', f'{avg_rel:.1f}%', rec])
            
            column_perf_df = pd.DataFrame(column_performance)
            column_perf_df.to_excel(writer, sheet_name='Column_Performance_Ranking', index=False, header=False)
            
            # 7-22. Individual Column Analysis Sheets (one per column)
            for column in self.target_columns:
                column_data = []
                
                # Column header
                column_data.append([f'=== {column.upper()} DETAILED ANALYSIS ===', '', '', '', ''])
                column_data.append(['', '', '', '', ''])
                
                # Column statistics
                col_stats = self.step2_stats['manual_validation_requirements'][column]
                col_reliability = self.step2_stats['reliability_breakdown'][column]
                
                column_data.append(['COLUMN PERFORMANCE SUMMARY', '', '', '', ''])
                column_data.append(['Total SKUs', col_stats['total_skus'], '', '', ''])
                column_data.append(['Automation Success Rate', f"{col_stats['automation_success_rate']:.1f}%", '', '', ''])
                column_data.append(['Manual Validation Required', f"{col_stats['manual_validation_percentage']:.1f}%", '', '', ''])
                column_data.append(['', '', '', '', ''])
                
                # Reliability breakdown
                column_data.append(['RELIABILITY BY AGREEMENT LEVEL', '', '', '', ''])
                column_data.append(['Agreement Level', 'Total Cases', 'Reliable', 'Unreliable', 'Reliability %'])
                
                for level in ['3_Models_Agree', '2_Models_Agree', '1_Model_Only', 'No_Agreement']:
                    level_data = col_reliability[level]
                    column_data.append([
                        level.replace('_', ' '),
                        level_data['total'],
                        level_data['reliable'],
                        level_data['unreliable'],
                        f"{level_data['reliability_percentage']:.1f}%"
                    ])
                
                column_data.append(['', '', '', '', ''])
                
                # Flag distribution
                flag_dist = self.reliability_df[f'{column}_Flag'].value_counts()
                column_data.append(['FLAG DISTRIBUTION', '', '', '', ''])
                column_data.append(['Flag Type', 'Count', 'Percentage', '', ''])
                for flag in ['Green', 'Yellow', 'Red']:
                    count = flag_dist.get(flag, 0)
                    percentage = (count / col_stats['total_skus']) * 100
                    column_data.append([flag, count, f'{percentage:.1f}%', '', ''])
                
                column_data.append(['', '', '', '', ''])
                
                # Sample cases that need manual review
                column_data.append(['SAMPLE CASES NEEDING MANUAL REVIEW', '', '', '', ''])
                column_data.append(['SKU', 'Ground Truth', 'Models Agreement', 'Flag', 'Reason'])
                
                red_cases = self.reliability_df[self.reliability_df[f'{column}_Flag'] == 'Red'].head(10)
                for _, row in red_cases.iterrows():
                    agreement_level = row.get(f'{column}_Agreement_Level', 'Unknown')
                    most_common = row.get(f'{column}_Most_Common_Value', 'N/A')
                    gt_value = row.get(f'GT_{column}', 'N/A')
                    
                    reason = f"Models agree on '{most_common}' but GT is '{gt_value}'"
                    column_data.append([
                        row['SKU'],
                        gt_value,
                        f"{agreement_level}: {most_common}",
                        'Red',
                        reason
                    ])
                
                column_df = pd.DataFrame(column_data)
                # Clean column name for sheet name (Excel sheet names have restrictions)
                sheet_name = f"{column}_Analysis"[:31]  # Excel sheet name limit
                column_df.to_excel(writer, sheet_name=sheet_name, index=False, header=False)
        
            # NEW: Add detailed pairwise model agreement sheets
            self.export_pairwise_agreement_drill_down(writer)
            
        print(f"Comprehensive results exported successfully to {output_file}")
    
    def export_pairwise_agreement_drill_down(self, writer):
        """Export detailed  analysis for pairwise model agreements"""
        print("\nExporting pairwise agreement analysis...")
        
        # Create a comprehensive for each pair
        for pair_key, pair_stats in self.pairwise_model_reliability.items():
            models_in_pair = pair_key.split('+')
            pair_display_name = pair_key.replace('+', '_')
            
            # Collect all cases where this specific pair agreed
            pair_drill_down_data = []
            
            # Add header
            pair_drill_down_data.append([f'=== {pair_key.replace("+", " + ")} AGREEMENT ANALYSIS ==='])
            pair_drill_down_data.append([''])
            pair_drill_down_data.append([f'Summary: {pair_stats["correct"]} correct out of {pair_stats["total"]} total agreements ({pair_stats["percentage"]:.1f}% accuracy)'])
            pair_drill_down_data.append([''])
            pair_drill_down_data.append(['DETAILED BREAKDOWN BY CASE'])
            pair_drill_down_data.append(['SKU', 'Column', 'Ground Truth', f'{models_in_pair[0]} Value', f'{models_in_pair[1]} Value', 'Agreed Value', 'Correct?', 'Status'])
            
            # Analyze each SKU and column to find cases where this pair agreed
            for idx in range(len(self.reliability_df)):
                sku = self.reliability_df.iloc[idx]['SKU']
                
                for column in self.target_columns:
                    agreement_level = self.model_agreement_df.iloc[idx].get(f'{column}_Agreement_Level', 'No_Agreement')
                    
                    # Only process 2-model agreement cases
                    if agreement_level == '2_Models_Agree':
                        # Get ground truth value
                        gt_value = str(self.gt_aligned.iloc[idx].get(column, '')).strip().lower()
                        
                        if not gt_value:  # Skip empty ground truth values
                            continue
                        
                        # Get model values
                        model_values = {}
                        for model in self.models:
                            model_value = self.model_agreement_df.iloc[idx].get(f'{model}_{column}', '').strip().lower()
                            model_values[model] = model_value
                        
                        most_common_value = self.model_agreement_df.iloc[idx].get(f'{column}_Most_Common_Value', '')
                        
                        # Check if this specific pair is the one agreeing
                        agreeing_models = []
                        for model in self.models:
                            model_val = model_values[model]
                            if model_val and model_val.lower() == most_common_value.lower():
                                agreeing_models.append(model)
                        
                        # Check if our target pair is the one agreeing
                        if len(agreeing_models) >= 2:
                            sorted_agreeing = sorted(agreeing_models[:2])
                            current_pair_key = "+".join(sorted_agreeing)
                            
                            if current_pair_key == pair_key:
                                # This is our target pair agreeing!
                                is_correct = self.fuzzy_match(gt_value, most_common_value)
                                status = "✅ CORRECT" if is_correct else "❌ INCORRECT"
                                
                                pair_drill_down_data.append([
                                    sku,
                                    column,
                                    gt_value,
                                    model_values[models_in_pair[0]],
                                    model_values[models_in_pair[1]],
                                    most_common_value,
                                    'YES' if is_correct else 'NO',
                                    status
                                ])
            
            # Add summary statistics
            pair_drill_down_data.append([''])
            pair_drill_down_data.append(['=== SUMMARY STATISTICS ==='])
            pair_drill_down_data.append([f'Total Agreement Cases', pair_stats['total']])
            pair_drill_down_data.append([f'Correct Predictions', pair_stats['correct']])
            pair_drill_down_data.append([f'Incorrect Predictions', pair_stats['total'] - pair_stats['correct']])
            pair_drill_down_data.append([f'Accuracy Rate', f"{pair_stats['percentage']:.1f}%"])
            
            # Convert to DataFrame and export
            pair_df = pd.DataFrame(pair_drill_down_data)
            sheet_name = f"Pair_{pair_display_name}_Detail"[:31]  # Excel sheet name limit
            pair_df.to_excel(writer, sheet_name=sheet_name, index=False, header=False)
        
        # Also create a summary sheet for all 3-model agreement cases
        all_models_drill_down = []
        all_models_drill_down.append(['=== ALL 3 MODELS AGREEMENT DETAIL ANALYSIS ==='])
        all_models_drill_down.append([''])
        all_models_drill_down.append([f'Summary: {self.all_models_agreement_reliability["correct"]} correct out of {self.all_models_agreement_reliability["total"]} total agreements ({self.all_models_agreement_reliability["percentage"]:.1f}% accuracy)'])
        all_models_drill_down.append([''])
        all_models_drill_down.append(['DETAILED BREAKDOWN BY CASE'])
        all_models_drill_down.append(['SKU', 'Column', 'Ground Truth', 'GPT Value', 'Deepseek_v3 Value', 'Deepseek_r1 Value', 'Agreed Value', 'Correct?', 'Status'])
        
        # Analyze each SKU and column to find 3-model agreement cases
        for idx in range(len(self.reliability_df)):
            sku = self.reliability_df.iloc[idx]['SKU']
            
            for column in self.target_columns:
                agreement_level = self.model_agreement_df.iloc[idx].get(f'{column}_Agreement_Level', 'No_Agreement')
                
                # Only process 3-model agreement cases
                if agreement_level == '3_Models_Agree':
                    # Get ground truth value
                    gt_value = str(self.gt_aligned.iloc[idx].get(column, '')).strip().lower()
                    
                    if not gt_value:  # Skip empty ground truth values
                        continue
                    
                    # Get model values
                    model_values = {}
                    for model in self.models:
                        model_value = self.model_agreement_df.iloc[idx].get(f'{model}_{column}', '').strip().lower()
                        model_values[model] = model_value
                    
                    most_common_value = self.model_agreement_df.iloc[idx].get(f'{column}_Most_Common_Value', '')
                    is_correct = self.fuzzy_match(gt_value, most_common_value)
                    status = "✅ CORRECT" if is_correct else "❌ INCORRECT"
                    
                    all_models_drill_down.append([
                        sku,
                        column,
                        gt_value,
                        model_values['GPT'],
                        model_values['Deepseek_v3'],
                        model_values['Deepseek_r1'],
                        most_common_value,
                        'YES' if is_correct else 'NO',
                        status
                    ])
        
        # Add summary statistics for 3-model agreements
        all_models_drill_down.append([''])
        all_models_drill_down.append(['=== SUMMARY STATISTICS ==='])
        all_models_drill_down.append([f'Total 3-Model Agreement Cases', self.all_models_agreement_reliability['total']])
        all_models_drill_down.append([f'Correct Predictions', self.all_models_agreement_reliability['correct']])
        all_models_drill_down.append([f'Incorrect Predictions', self.all_models_agreement_reliability['total'] - self.all_models_agreement_reliability['correct']])
        all_models_drill_down.append([f'Accuracy Rate', f"{self.all_models_agreement_reliability['percentage']:.1f}%"])
        
        # Convert to DataFrame and export
        all_models_df = pd.DataFrame(all_models_drill_down)
        all_models_df.to_excel(writer, sheet_name='All3Models_Detail', index=False, header=False)
        
        print(f"Pairwise detail analysis exported for {len(self.pairwise_model_reliability)} pairs + 3-model agreement cases")
    
    def run_enhanced_analysis(self):
        """Run the complete enhanced flagging system analysis"""
        print("="*60)
        print("STARTING ENHANCED GROUND TRUTH FLAGGING SYSTEM ANALYSIS")
        print("="*60)
        
        # Step 1: Model Agreement Analysis
        self.step1_model_agreement_analysis()
        
        # Step 2: Ground Truth Reliability Analysis
        self.step2_ground_truth_reliability_analysis()
        
        # Step 3: Create comprehensive visualizations
        self.create_comprehensive_visualizations()
        
        # Step 4: Export comprehensive results
        self.export_comprehensive_results()
        
        print("\n" + "="*60)
        print("ENHANCED ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\nFiles generated:")
        print("- enhanced_flagging_system_analysis.png - Comprehensive charts and graphs")
        print("- enhanced_flagging_results.xlsx - Detailed analysis with multiple sheets")
        
        # Print final summary
        total_skus = len(self.reliability_df)
        total_entries = total_skus * len(self.target_columns)
        
        # Calculate overall flags
        all_flags = []
        for column in self.target_columns:
            all_flags.extend(self.reliability_df[f'{column}_Flag'].tolist())
        
        green_total = all_flags.count('Green')
        yellow_total = all_flags.count('Yellow')
        red_total = all_flags.count('Red')
        
        print(f"\n=== FINAL SYSTEM PERFORMANCE SUMMARY ===")
        print(f"Total SKUs Analyzed: {total_skus}")
        print(f"Total Column Entries: {total_entries}")
        print(f"Automation Success Rate: {green_total/total_entries*100:.1f}%")
        print(f"Manual Validation Required: {red_total/total_entries*100:.1f}%")
        print(f"Low Priority Reviews: {yellow_total/total_entries*100:.1f}%")
        
        # SKU-level summary
        sku_stats = self.step2_stats['sku_correction_stats']
        print(f"\nAverage corrections needed per SKU: {sku_stats['corrections_per_sku']['mean']:.1f}")
        print(f"SKUs needing zero corrections: {sku_stats['sku_correction_distribution'].get(0, 0)}")
        
        return self.reliability_df, self.step1_stats, self.step2_stats

def main():
    """Main execution function"""
    # Initialize the enhanced flagging system
    flagging_system = EnhancedGroundTruthFlaggingSystem(
        ground_truth_file="Ground Truths.xlsx",
        llm_comparison_file="llm_enrichment_comparison_new.xlsx"
    )
    
    # Run complete enhanced analysis
    results_df, step1_stats, step2_stats = flagging_system.run_enhanced_analysis()
    
    return flagging_system, results_df, step1_stats, step2_stats

if __name__ == "__main__":
    flagging_system, results, step1_stats, step2_stats = main()