import numpy as np
import scipy as sp
import scipy.ndimage
import scipy.signal
from scipy.stats import zscore, norm

import zarr
import pandas as pd
import random
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
from statsmodels.stats.contingency_tables import mcnemar

def calculate_pvalue(sessname, permutation, path_results):
    """
    FUNCTION: Calculates the p-values and significance percentages for Granger causality (GC) results across multiple conditions
    and alignments. To do so, the function compares the observed GC values to shuffled (permuted) data to compute the p-values, 
    and it also computes the percentage of GC pairs that are significant.

    INPUT:
    - index: Integer, the index of the session to process in the valid units file.
    - threshold: Float, the significance threshold for the p-value (e.g., 0.05).
    - path_results: String, path to the directory containing GC results for different sessions and conditions.

    OUTPUT:
    - Saves the computed p-values for each pair of channels/neuron to a CSV file for each condition and alignment.
    
    NOTE:
    - The function works with two alignments ('ccue_aligned' and 'icue_aligned') and four conditions ('lp', 'rp', 'ld', 'rd').
    """

    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'rp', 'ld', 'rd']

    significance_percentages = {}

    for alignment_id, alignment in enumerate(alignments):
        significance_percentages[alignment] = {}
        for condition_id, condition in enumerate(conditions):
            path = path_results + '/' + sessname + '/' + alignment + '/' + condition
            GC_main = np.loadtxt(path + '/GC_results_main.csv', delimiter=',')
            # GC_shuffles = np.loadtxt(path + '/GC_results_shuffles.csv', delimiter=',') # only 1st 100 permutations
            GC_shuffles = np.concatenate([np.loadtxt(path + '/GC_results_shuffles.csv', delimiter=','),np.loadtxt(path + '/GC_results_shuffles_2.csv', delimiter=',')],axis=1)
            p = np.zeros(len(GC_main))
            for pair_i, GC_shuffles_pair_i in enumerate(GC_shuffles):
                p[pair_i] = np.sum(GC_shuffles_pair_i >= GC_main[pair_i]) / permutation  # compute p-value

            np.savetxt(path + '/pvalue.csv', p)  # save p-values

def process_pvalue_data(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Processes Granger Causality (GC) p-value data for multiple sessions, alignments, and conditions,
    identifying significant connections based on a threshold.

    Parameters:
        path_to_results (str): Path to the directory containing session result files.
        path_to_sessions (str): Path to the directory containing session subdirectories.
        threshold_pvalue (float): P-value threshold for determining significant connections.

    Returns:
        tuple: A tuple containing:
            - significant_total_pairs (list): A 3D list where entries correspond to GC values 
              for each alignment, condition, and GC direction (PFC->PFC, MD->PFC, PFC->MD, MD->MD).
            - connections (numpy.ndarray): A 1D array with counts of connections for each GC direction.
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_sessions)
        if os.path.isdir(os.path.join(path_to_sessions, name, 'icue_aligned', 'rd'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    significant_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'PFC-MD'. 'MD-MD']:
    connections = np.zeros(4)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # if ~np.any(np.isin(session, ['D15_170617', 'D15_170619', 'T12_170915', 'T12_170916', 'T12_170917'])):

            # Load session data to get PFC and MD unit indices
            with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
                data = file.read()

            # Extract PFC and MD unit counts
            PFC_units_start = data.find("PL: [") + len("PL: [")
            PFC_units_end = data.find("]", PFC_units_start)
            PFC_units_content = data[PFC_units_start:PFC_units_end]
            
            MD_units_start = data.find("MD: [") + len("MD: [")
            MD_units_end = data.find("]", MD_units_start)
            MD_units_content = data[MD_units_start:MD_units_end]

            # Convert extracted data into lists
            PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
            PFC_number = len(PFC_units) * int(PFC_units[0] != '')
            
            MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
            MD_number = len(MD_units) * int(MD_units[0] != '')

            connections[0]+= PFC_number**2-PFC_number
            connections[1]+= PFC_number*MD_number
            connections[2]+= MD_number*PFC_number
            connections[3]+= MD_number**2-MD_number

            for i, alignment in enumerate(alignments):
                for j, condition in enumerate(conditions):
                        # Load the GC data
                        path_pvalue = f'{path_to_results}/{session}/{alignment}/{condition}/pvalue.csv'
                        pvalue = np.loadtxt(path_pvalue).reshape(PFC_number + MD_number, PFC_number + MD_number)
                        pvalue = (pvalue < threshold_pvalue).astype('int')
                        pvalue[np.eye(PFC_number + MD_number, dtype=bool)] = -1 # make -1 elements in diagonal

                        # Update GC_total_pairs based on PFC and MD counts and connections
                        if PFC_number > 1:
                            # PFC->PFC
                            significant_total_pairs[i][j][0].extend(pvalue[:PFC_number, :PFC_number][pvalue[:PFC_number, :PFC_number]!=-1].tolist())
                            
                        if PFC_number > 1 and MD_number > 1:
                            # MD->PFC
                            significant_total_pairs[i][j][1].extend(pvalue[PFC_number:, :PFC_number][pvalue[PFC_number:, :PFC_number]!=-1].tolist())
                            # PFC->MD
                            significant_total_pairs[i][j][2].extend(pvalue[:PFC_number, PFC_number:][pvalue[:PFC_number, PFC_number:]!=-1].tolist())

                        if MD_number > 1:
                            # MD->MD
                            significant_total_pairs[i][j][3].extend(pvalue[PFC_number:, PFC_number:][pvalue[PFC_number:, PFC_number:]!=-1].tolist())

    # join 2 defer conditions for context cue:
    significant_total_pairs[0][1:3] = [[significant_total_pairs[0][1][i]+significant_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]

    return significant_total_pairs, connections.astype('int')

def process_pvalue_data_cnd(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Processes Granger Causality (GC) p-value data for multiple sessions, alignments, and conditions,
    identifying significant connections based on a threshold.

    Parameters:
        path_to_results (str): Path to the directory containing session result files.
        path_to_sessions (str): Path to the directory containing session subdirectories.
        threshold_pvalue (float): P-value threshold for determining significant connections.

    Returns:
        tuple: A tuple containing:
            - significant_total_pairs (list): A 3D list where entries correspond to GC values 
              for each alignment, condition, and GC direction (PFC->PFC, MD->PFC, PFC->MD, MD->MD).
            - connections (numpy.ndarray): A 1D array with counts of connections for each GC direction.
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_sessions)
        if os.path.isdir(os.path.join(path_to_sessions, name, 'icue_aligned', 'rd'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    significant_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'PFC-MD'. 'MD-MD']:
    connections = np.zeros(4)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # if ~np.any(np.isin(session, ['D15_170617', 'D15_170619', 'T12_170915', 'T12_170916', 'T12_170917'])):

            # Load session data to get PFC and MD unit indices
            with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
                data = file.read()

            # Extract PFC and MD unit counts
            PFC_units_start = data.find("PL: [") + len("PL: [")
            PFC_units_end = data.find("]", PFC_units_start)
            PFC_units_content = data[PFC_units_start:PFC_units_end]
            
            MD_units_start = data.find("MD: [") + len("MD: [")
            MD_units_end = data.find("]", MD_units_start)
            MD_units_content = data[MD_units_start:MD_units_end]

            # Convert extracted data into lists
            PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
            PFC_number = len(PFC_units) * int(PFC_units[0] != '')
            
            MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
            MD_number = len(MD_units) * int(MD_units[0] != '')

            connections[0]+= PFC_number**2-PFC_number
            connections[1]+= PFC_number*MD_number
            connections[2]+= MD_number*PFC_number
            connections[3]+= MD_number**2-MD_number

            for i, alignment in enumerate(alignments):
                for j, condition in enumerate(conditions):
                        # Load the GC data
                        path_pvalue = f'{path_to_results}/{session}/{alignment}/{condition}/pvalue.csv'
                        pvalue = np.loadtxt(path_pvalue).reshape(PFC_number + MD_number, PFC_number + MD_number)
                        pvalue = (pvalue < threshold_pvalue).astype('int')
                        pvalue[np.eye(PFC_number + MD_number, dtype=bool)] = -1 # make -1 elements in diagonal

                        # Update GC_total_pairs based on PFC and MD counts and connections
                        if PFC_number > 1:
                            # PFC->PFC
                            significant_total_pairs[i][j][0].extend(pvalue[:PFC_number, :PFC_number][pvalue[:PFC_number, :PFC_number]!=-1].tolist())
                            
                        if PFC_number > 1 and MD_number > 1:
                            # MD->PFC
                            significant_total_pairs[i][j][1].extend(pvalue[PFC_number:, :PFC_number][pvalue[PFC_number:, :PFC_number]!=-1].tolist())
                            # PFC->MD
                            significant_total_pairs[i][j][2].extend(pvalue[:PFC_number, PFC_number:][pvalue[:PFC_number, PFC_number:]!=-1].tolist())

                        if MD_number > 1:
                            # MD->MD
                            significant_total_pairs[i][j][3].extend(pvalue[PFC_number:, PFC_number:][pvalue[PFC_number:, PFC_number:]!=-1].tolist())

    return significant_total_pairs, connections.astype('int')

def process_pvalue_data_sessions(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Processes Granger Causality (GC) p-value data for sessions, alignments, and conditions,
    calculating the mean of significant connections when neuron counts meet specific thresholds.

    Parameters:
        path_to_results (str): Path to the directory containing session result files.
        path_to_sessions (str): Path to the directory containing session subdirectories.
        threshold_pvalue (float): P-value threshold for determining significant connections.

    Returns:
        tuple: A tuple containing:
            - significant_total_pairs (list): A 3D list where each entry is the mean of GC values 
              for each alignment, condition, and GC direction (PFC->PFC, MD->PFC, PFC->MD, MD->MD).
            - connections (numpy.ndarray): A 1D array with counts of sessions meeting neuron thresholds 
              for each GC direction.
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_sessions)
        if os.path.isdir(os.path.join(path_to_sessions, name, 'icue_aligned', 'rd'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    significant_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'PFC-MD'. 'MD-MD']:
    connections = np.zeros(4)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # Load session data to get PFC and MD unit indices
        with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
            data = file.read()

        # Extract PFC and MD unit counts
        PFC_units_start = data.find("PL: [") + len("PL: [")
        PFC_units_end = data.find("]", PFC_units_start)
        PFC_units_content = data[PFC_units_start:PFC_units_end]
        
        MD_units_start = data.find("MD: [") + len("MD: [")
        MD_units_end = data.find("]", MD_units_start)
        MD_units_content = data[MD_units_start:MD_units_end]

        # Convert extracted data into lists
        PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
        PFC_number = len(PFC_units) * int(PFC_units[0] != '')
        
        MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
        MD_number = len(MD_units) * int(MD_units[0] != '')

        n_neurons_threshold = [False,False,False]
        if (PFC_number)>3 and (PFC_number)>25:
            connections[0]+= 1
            n_neurons_threshold[0] = True
        if (MD_number)>3 and (MD_number)>25:
            connections[3]+= 1
            n_neurons_threshold[2] = True
        if n_neurons_threshold[2]*n_neurons_threshold[0]:
            connections[1]+= 1
            connections[2]+= 1
            n_neurons_threshold[1] = True

        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                # Load the GC data
                path_pvalue = f'{path_to_results}/{session}/{alignment}/{condition}/pvalue.csv'
                pvalue = np.loadtxt(path_pvalue).reshape(PFC_number + MD_number, PFC_number + MD_number)
                pvalue = (pvalue < threshold_pvalue).astype('int')
                pvalue[np.eye(PFC_number + MD_number, dtype=bool)] = -1 # make -1 elements in diagonal

                # Update GC_total_pairs based on PFC and MD counts and connections
                if n_neurons_threshold[0]:
                    # PFC->PFC
                    significant_total_pairs[i][j][0].append(np.mean(pvalue[:PFC_number, :PFC_number][pvalue[:PFC_number, :PFC_number]!=-1]))
                    
                if n_neurons_threshold[1]:
                    # MD->PFC
                    significant_total_pairs[i][j][1].append(np.mean(pvalue[PFC_number:, :PFC_number][pvalue[PFC_number:, :PFC_number]!=-1]))
                    # PFC->MD
                    significant_total_pairs[i][j][2].append(np.mean(pvalue[:PFC_number, PFC_number:][pvalue[:PFC_number, PFC_number:]!=-1]))

                if n_neurons_threshold[2]:
                    # MD->MD
                    significant_total_pairs[i][j][3].append(np.mean(pvalue[PFC_number:, PFC_number:][pvalue[PFC_number:, PFC_number:]!=-1]))

    # join 2 defer conditions for context cue:
    significant_total_pairs[0][1:3] = [[significant_total_pairs[0][1][i]+significant_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]

    return significant_total_pairs, connections.astype('int')

def significance_bootstrap_error(data, boostrap_steps=5000):
    """
    Computes the estimated error for the mean of the data using bootstrap sampling.

    Parameters:
        data (list or array-like): The dataset for which the bootstrap error is to be calculated.
        bootstrap_steps (int, optional): Number of bootstrap samples to draw. Default is 5000.

    Returns:
        np.ndarray: A 2x1 array containing the bootstrap error margins:
                    - errors[0]: The lower error margin (mean minus the 5th percentile of bootstrap samples).
                    - errors[1]: The upper error margin (95th percentile of bootstrap samples minus the mean).
    """
    
    means = np.zeros(boostrap_steps)
    errors = np.zeros((2,1))
    for sample in range(boostrap_steps):
        means[sample] = np.mean(np.array(random.choices(data, k=len(data))))
    errors[0] = np.abs((np.mean(means)-np.percentile(means, 5))*100)
    errors[1] = np.abs((np.percentile(means, 95)-np.mean(means))*100)

    return errors

def mcneimartest(data1, data2):
    """
    Performs McNemar's test on paired binary data to assess if there is a significant difference.

    Parameters:
        data1 (array-like): Binary outcomes for condition 1 (e.g., 0 or 1).
        data2 (array-like): Binary outcomes for condition 2 (e.g., 0 or 1).

    Returns:
        float: The p-value from McNemar's test.
    """
    
    data1 = pd.Series(data1)
    data2 = pd.Series(data2)
    
    contingency_table = pd.crosstab(data1, data2)
    test = mcnemar(contingency_table, exact=False, correction=False)
    pvalue = test.pvalue

    return pvalue

def significance_plot(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Generates and saves a significance plot based on Granger Causality (GC) data.

    Args:
        path_to_results (str): Path to the directory where results will be saved and where the GC is.
        path_to_sessions (str): Path to the directory containing session data.
        threshold_pvalue (float): P-value threshold for determining significance.

    Returns:
        None
    """
    # Import GC stats
    significant_total_pairs, connections = process_pvalue_data(path_to_results, path_to_sessions, threshold_pvalue)
    
    # Define labels and colors
    condition_labels_ccue = ['left prep', 'defr', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)
    plt.suptitle('Mean % of significant links during context epoch                                                               Mean % of significant links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('% significance')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        significant_list = [significant_total_pairs[alignment][j][direction] for j in range(len(x_labels))]

        # Make x-axis:
        if alignment == 0:  # ccue
            xaxis = [1, 0, 2]
        else:  # icue
            xaxis = [0, 1, 2, 3]
        
        # Create plot
        for i in range(len(x_labels)):
            plt.errorbar(x=xaxis[i], y=np.mean(significant_list[i])*100,
                        yerr=significance_bootstrap_error(significant_list[i]),
                         color=color_scheme[i], fmt='o', markersize=4)
        
        plt.xticks(ticks=xaxis, labels=x_labels)

        # Perform test for significance
        # Track the last used y position for each comparison
        last_y_position = plt.gca().get_ylim()[1]
        y_max = 15

        # Group pairs by distance (dist)
        dist_pairs = {}
        for i in range(len(x_labels)):
            for j in range(i + 1, len(x_labels)):
                dist = j - i - 1
                if dist not in dist_pairs:
                    dist_pairs[dist] = []
                dist_pairs[dist].append((i, j))

        # Process each group of pairs by increasing dist
        for dist in sorted(dist_pairs.keys()):
            for i, j in dist_pairs[dist]:

                # Perform the McNemar's contingency test between the two groups
                # Make an exception for defer (beccause they have been computed separatedly)
                if alignment == 0 and i==1:
                    p_value = (mcneimartest(significant_list[i][:len(significant_list[i])//2], significant_list[j]) + mcneimartest(significant_list[i][len(significant_list[i])//2:], significant_list[j]))/2
                elif alignment == 0 and j==1:
                    p_value = (mcneimartest(significant_list[i], significant_list[j][:len(significant_list[j])//2]) + mcneimartest(significant_list[i], significant_list[j][len(significant_list[j])//2:]))/2
                else:
                    p_value = mcneimartest(significant_list[i], significant_list[j])

                # Determine significance level for annotation:
                significance = ''
                if p_value < 0.001:
                    significance = '***'
                elif p_value < 0.01:
                    significance = '**'
                elif p_value < 0.05:
                    significance = '*'

                # Annotate significance if there's a significant difference
                if significance:
                    # print(x_labels[i],x_labels[j], p_value, significance)
                    # Calculate the position for the line and annotation
                    x1, x2 = xaxis[i], xaxis[j]
                    
                    # Dynamically adjust y position based on dist
                    y_pos_line = last_y_position
                    y_pos_text = y_pos_line + (0.015 * y_max)
                    
                    # Plot the line for significance and annotation
                    plt.plot([x1, x1, x2, x2], [y_pos_line, y_pos_line + 0.02 * y_max, y_pos_line + 0.02 * y_max, y_pos_line], color='black')
                    plt.text((x1 + x2) / 2, y_pos_text, significance, ha='center', fontsize=10, color='black', weight='bold')
                    
                    # Update last_y_position to the latest annotation height
                    last_y_position = y_pos_line + 0.05 * y_max
        
        # plt.ylim(5,27)
    # Adding legend for p-value significance levels
    plt.figtext(0.5, 0, 'McNemar test * p < 0.05; ** p < 0.01; *** p < 0.001', ha='center', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{path_to_results}/GC_significant.png')
    plt.show()

def significance_barplot(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Generates and saves a barplot representing the percentage of significant GC links.

    Args:
        path_to_results (str): Path to the directory where results will be saved and where the GC data is.
        path_to_sessions (str): Path to the directory containing session data.
        threshold_pvalue (float): P-value threshold for determining significance.

    Returns:
        None
    """

    # Import GC stats
    significant_total_pairs, connections = process_pvalue_data(path_to_results, path_to_sessions, threshold_pvalue)
    
    # Define labels and colors
    condition_labels_ccue = ['left prep', 'defr', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)
    plt.suptitle('Mean % of significant links during context epoch                                                               Mean % of significant links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('% significance')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        significant_list = [significant_total_pairs[alignment][j][direction] for j in range(len(x_labels))]

        # Make x-axis:
        if alignment == 0:  # ccue
            xaxis = [1, 0, 2]
        else:  # icue
            xaxis = [0, 1, 2, 3]
        
        # Create plot
        for i in range(len(x_labels)):
            plt.bar(x=xaxis[i], height=np.mean(significant_list[i])*100,
                        width=0.5, color=color_scheme[i])
        
        plt.xticks(ticks=xaxis, labels=x_labels)

        # Perform test for significance
        # Track the last used y position for each comparison
        last_y_position = plt.gca().get_ylim()[1]
        y_max = 15

        # Group pairs by distance (dist)
        dist_pairs = {}
        for i in range(len(x_labels)):
            for j in range(i + 1, len(x_labels)):
                dist = j - i - 1
                if dist not in dist_pairs:
                    dist_pairs[dist] = []
                dist_pairs[dist].append((i, j))

        # Process each group of pairs by increasing dist
        for dist in sorted(dist_pairs.keys()):
            for i, j in dist_pairs[dist]:

                # Perform the McNemar's contingency test between the two groups
                # Make an exception for defer (beccause they have been computed separatedly)
                if alignment == 0 and i==1:
                    p_value = (mcneimartest(significant_list[i][:len(significant_list[i])//2], significant_list[j]) + \
                    mcneimartest(significant_list[i][len(significant_list[i])//2:], significant_list[j]))/2
                elif alignment == 0 and j==1:
                    p_value = (mcneimartest(significant_list[i], significant_list[j][:len(significant_list[j])//2]) + \
                    mcneimartest(significant_list[i], significant_list[j][len(significant_list[j])//2:]))/2
                else:
                    p_value = mcneimartest(significant_list[i], significant_list[j])

                # Determine significance level for annotation:
                significance = ''
                if p_value < 0.001:
                    significance = '***'
                elif p_value < 0.01:
                    significance = '**'
                elif p_value < 0.05:
                    significance = '*'

                # Annotate significance if there's a significant difference
                if significance:
                    # print(x_labels[i],x_labels[j], p_value, significance)
                    # Calculate the position for the line and annotation
                    x1, x2 = xaxis[i], xaxis[j]
                    
                    # Dynamically adjust y position based on dist
                    y_pos_line = last_y_position
                    y_pos_text = y_pos_line + (0.015 * y_max)
                    
                    # Plot the line for significance and annotation
                    plt.plot([x1, x1, x2, x2], [y_pos_line, y_pos_line + 0.02 * y_max, y_pos_line + 0.02 * y_max, y_pos_line], color='black')
                    plt.text((x1 + x2) / 2, y_pos_text, significance, ha='center', fontsize=10, color='black', weight='bold')
                    
                    # Update last_y_position to the latest annotation height
                    last_y_position = y_pos_line + 0.1 * y_max
        
        plt.ylim(0,27)
    # Adding legend for p-value significance levels
    plt.figtext(0.5, 0, 'McNemar test * p < 0.05; ** p < 0.01; *** p < 0.001', ha='center', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{path_to_results}/GC_significant_barplot.png')
    plt.show()

def significance_plot_sessions(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Generates and displays a significance plot across sessions for GC data.

    Args:
        path_to_results (str): Path to the directory where results will be saved and where the data is.
        path_to_sessions (str): Path to the directory containing session data.
        threshold_pvalue (float): P-value threshold for determining significance.

    Returns:
        None
    """
        
    # Import GC stats
    significant_total_pairs, connections = process_pvalue_data_sessions(path_to_results, path_to_sessions, threshold_pvalue)
    
    # Define labels and colors
    condition_labels_ccue = ['left prep', 'defr', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)
    plt.suptitle('Mean % of significant links during context epoch                                                               Mean % of significant links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('% significance')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        significant_list = [significant_total_pairs[alignment][j][direction] for j in range(len(x_labels))]

        # Make x-axis:
        if alignment == 0:  # ccue
            xaxis = [1, 0, 2]
        else:  # icue
            xaxis = [0, 1, 2, 3]
        
        # Create plot
        for i in range(len(x_labels)):
            plt.errorbar(x=xaxis[i], y=np.mean(significant_list[i])*100,
                        yerr=significance_bootstrap_error(significant_list[i]),
                         color=color_scheme[i], fmt='o', markersize=4)
        
        plt.xticks(ticks=xaxis, labels=x_labels)

    # Adding legend for p-value significance levels

    plt.tight_layout()
    # plt.savefig(f'{path_to_results}/GC_significant.png')
    plt.show()

def significance_plot_between_cdn(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Generates and displays a significance plot comparing GC links between conditions.

    Args:
        path_to_results (str): Path to the directory where results will be saved.
        path_to_sessions (str): Path to the directory containing session data.
        threshold_pvalue (float): P-value threshold for determining significance.

    Returns:
        None
    """

    # Import GC stats
    significant_total_pairs, connections = process_pvalue_data_cnd(path_to_results, path_to_sessions, threshold_pvalue)
    
    # Define labels and colors
    condition_labels = ['left prep', 'left defr', 'right defr', 'right prep']
    colors = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, r'$\text{PL} \rightarrow \text{PL}$'),
        (2, 3, r'$\text{MD} \rightarrow \text{MD}$'),
        (3, 2, r'$\text{PL} \rightarrow \text{MD}$'),
        (4, 1, r'$\text{MD} \rightarrow \text{PL}$'),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, direction, title in subplot_configs:
        plt.subplot(2, 2, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('% significance')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        significant_list = [[significant_total_pairs[0][j][direction], \
                             significant_total_pairs[1][j][direction]] for j in range(len(condition_labels))]

        # Make x-axis:
        xaxis = [0, 1, 2, 3]
        
        # Create plot
        for i in range(len(condition_labels)):
            plt.errorbar(x=xaxis[i], y=np.mean(significant_list[i][0])*100,
                         color=colors[i], fmt='o', markersize=4)
            plt.errorbar(x=xaxis[i]+0.5, y=np.mean(significant_list[i][1])*100,
                         color=colors[i], fmt='o', markersize=4)
            # Perform test for significance
            p_value = mcneimartest(significant_list[i][0], significant_list[i][1])

            # Determine significance level for annotation:
            significance = ''
            if p_value < 0.001:
                significance = '***'
            elif p_value < 0.01:
                significance = '**'
            elif p_value < 0.05:
                significance = '*'
            
            # Plot the line for significance and annotation
            y_max = plt.gca().get_ylim()[1]
            plt.plot([xaxis[i], xaxis[i], xaxis[i]+.5, xaxis[i]+.5], 
                     [y_max, y_max + 0.02 * y_max, y_max + 0.02 * y_max, y_max],
                     color='black')
            plt.text(xaxis[i]+.25, y_max + (0.015 * y_max),
                     significance, ha='center', fontsize=10, color='black', weight='bold')

        plt.xticks(ticks=xaxis, labels=condition_labels)

        # plt.ylim(5,27)
    # Adding legend for p-value significance levels
    plt.figtext(0.5, 0, 'McNemar test * p < 0.05; ** p < 0.01; *** p < 0.001', ha='center', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{path_to_results}/GC_significant_cnd.png')
    plt.show()

def significance_plot_icue(path_to_results, path_to_sessions, threshold_pvalue):
    """
    Generates and displays a significance plot comparing GC links between only prepare vs defer and right vs left in icue.

    Args:
        path_to_results (str): Path to the directory where results will be saved.
        path_to_sessions (str): Path to the directory containing session data.
        threshold_pvalue (float): P-value threshold for determining significance.

    Returns:
        None
    """
        
    # Import GC stats
    significant_total_pairs, _ = process_pvalue_data(path_to_results, path_to_sessions, threshold_pvalue)
    
    plt.figure(figsize=(5, 4), dpi=300)

    prep_defr_PL = np.mean([np.abs(np.mean(significant_total_pairs[1][0][0]))-np.mean(significant_total_pairs[1][1][0]),
                           np.abs(np.mean(significant_total_pairs[1][2][0])-np.mean(significant_total_pairs[1][3][0]))])*100
    
    prep_defr_MD = np.mean([np.abs(np.mean(significant_total_pairs[1][0][3])-np.mean(significant_total_pairs[1][1][3])),
                           np.abs(np.mean(significant_total_pairs[1][2][3])-np.mean(significant_total_pairs[1][3][3]))])*100

    r_l_PL = np.mean([np.abs(np.mean(significant_total_pairs[1][0][0])-np.mean(significant_total_pairs[1][3][0])),
                           np.abs(np.mean(significant_total_pairs[1][1][0])-np.mean(significant_total_pairs[1][2][0]))])*100
    
    r_l_MD = np.mean([np.abs(np.mean(significant_total_pairs[1][0][3])-np.mean(significant_total_pairs[1][3][3])),
                           np.abs(np.mean(significant_total_pairs[1][1][3])-np.mean(significant_total_pairs[1][2][3]))])*100
    

    plt.scatter([0,1], [prep_defr_PL, r_l_PL], marker='^', c='k', label='PL')
    plt.scatter([0,1], [prep_defr_MD, r_l_MD], marker='o', c='k', label='MD')
    plt.legend()
    plt.xticks([0,1], ['|prep-defr|', '|right-left|'])
    plt.xlim(-0.5, 1.5)
    plt.ylabel('|% significant|')
    plt.title('Differences between conditions during instruction period')


    plt.savefig(f'{path_to_results}/GC_significant_icue.png')
    plt.show()

def process_gc_data(path_to_results):
    """
    Processes Granger Causality (GC) data across multiple sessions, alignments, 
    and conditions, extracting GC values for PFC and MD unit connections and 
    organizing them by GC direction pairs.

    Parameters:
        path_to_results (str): Path to the directory containing session data files.

    Returns:
        tuple:
            - GC_total_pairs (list): A 3D list where each element contains GC values 
              for specific alignments, conditions, and connection directions.
            - connections (numpy.ndarray): An array indicating the total number 
              of connections for ['PFC-PFC', 'MD-PFC', 'MD-MD'].
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_results)
        if os.path.isdir(os.path.join(path_to_results, name, 'ccue_aligned'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    GC_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'MD-MD']:
    connections = np.zeros(3)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # Load session data to get PFC and MD unit indices
        with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
            data = file.read()

        # Extract PFC and MD unit counts
        PFC_units_start = data.find("PL: [") + len("PL: [")
        PFC_units_end = data.find("]", PFC_units_start)
        PFC_units_content = data[PFC_units_start:PFC_units_end]
        
        MD_units_start = data.find("MD: [") + len("MD: [")
        MD_units_end = data.find("]", MD_units_start)
        MD_units_content = data[MD_units_start:MD_units_end]

        # Convert extracted data into lists
        PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
        PFC_number = len(PFC_units) * int(PFC_units[0] != '')
        
        MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
        MD_number = len(MD_units) * int(MD_units[0] != '')

        connections[0]+= PFC_number**2-PFC_number
        connections[1]+= PFC_number*MD_number
        connections[2]+= MD_number**2-MD_number

        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                try:
                    # Load the GC data
                    path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                    GC = np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)

                    # Update GC_total_pairs based on PFC and MD counts and connections
                    if PFC_number > 1:
                        # PFC->PFC
                        GC_total_pairs[i][j][0].extend(GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1].tolist())
                        

                    if PFC_number > 1 and MD_number > 1:
                        # MD->PFC
                        GC_total_pairs[i][j][1].extend(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1].tolist())
                        # PFC->MD
                        GC_total_pairs[i][j][2].extend(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1].tolist())

                    if MD_number > 1:
                        # MD->MD
                        GC_total_pairs[i][j][3].extend(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1].tolist())
                except:
                    continue

    # join 2 defer conditions for context cue:
    GC_total_pairs[0][1:3] = [[GC_total_pairs[0][1][i]+GC_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]


    return GC_total_pairs, connections.astype('int')

def process_gc_data_sessions(path_to_results):
    """
    Processes Granger Causality (GC) data to calculate mean and median GC values 
    across sessions, alignments, and conditions for PFC and MD unit connections.

    Parameters:
        path_to_results (str): Path to the directory containing session data files.

    Returns:
        tuple:
            - GC_total_pairs (list): A 3D list where each element contains mean 
              and median GC values for specific alignments, conditions, and 
              connection directions.
            - connections (numpy.ndarray): An array indicating the total number 
              of connections for ['PFC-PFC', 'MD-PFC', 'MD-MD'].
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_results)
        if os.path.isdir(os.path.join(path_to_results, name, 'ccue_aligned'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    GC_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'MD-MD']:
    connections = np.zeros(3)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # Load session data to get PFC and MD unit indices
        with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
            data = file.read()

        # Extract PFC and MD unit counts
        PFC_units_start = data.find("PL: [") + len("PL: [")
        PFC_units_end = data.find("]", PFC_units_start)
        PFC_units_content = data[PFC_units_start:PFC_units_end]
        
        MD_units_start = data.find("MD: [") + len("MD: [")
        MD_units_end = data.find("]", MD_units_start)
        MD_units_content = data[MD_units_start:MD_units_end]

        # Convert extracted data into lists
        PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
        PFC_number = len(PFC_units) * int(PFC_units[0] != '')
        
        MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
        MD_number = len(MD_units) * int(MD_units[0] != '')

        connections[0]+= PFC_number**2-PFC_number
        connections[1]+= PFC_number*MD_number
        connections[2]+= MD_number**2-MD_number

        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                # Load the GC data
                path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                GC = np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)

                # Update GC_total_pairs based on PFC and MD counts and connections
                if PFC_number > 1:
                    # PFC->PFC
                    GC_total_pairs[i][j][0].append([np.mean(GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1]),
                                                   np.median(GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1])])
                    
                if PFC_number > 1 and MD_number > 1:
                    # MD->PFC
                    GC_total_pairs[i][j][1].append([np.mean(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1]),
                                                   np.median(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1])])
                    # PFC->MD
                    GC_total_pairs[i][j][2].append([np.mean(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1]),
                                                   np.median(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1])])

                if MD_number > 1:
                    # MD->MD
                    GC_total_pairs[i][j][3].append([np.mean(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1]),
                                                   np.median(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1])])

    # join 2 defer conditions for context cue:
    GC_total_pairs[0][1:3] = [[GC_total_pairs[0][1][i]+GC_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]

    return GC_total_pairs, connections.astype('int')

def process_gc_data_sessions_thresholded(path_to_results, threshold):
    """
    Processes Granger Causality (GC) data across sessions, applying a threshold 
    to identify and exclude connections below the threshold across all conditions.

    Parameters:
        path_to_results (str): Path to the directory containing session data files.
        threshold (float): Threshold value for excluding connections with GC 
                           values below this threshold in all conditions.

    Returns:
        tuple:
            - GC_total_pairs (list): A 3D list where each element contains mean 
              and median GC values for specific alignments, conditions, and 
              connection directions, excluding below-threshold connections.
            - connections (numpy.ndarray): An array indicating the total number 
              of connections for ['PFC-PFC', 'MD-PFC', 'PFC-MD', 'MD-MD'].
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_results)
        if os.path.isdir(os.path.join(path_to_results, name, 'ccue_aligned'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    GC_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'PFC-MD', 'MD-MD']:
    connections = np.zeros(4)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # Load session data to get PFC and MD unit indices
        with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
            data = file.read()

        # Extract PFC and MD unit counts
        PFC_units_start = data.find("PL: [") + len("PL: [")
        PFC_units_end = data.find("]", PFC_units_start)
        PFC_units_content = data[PFC_units_start:PFC_units_end]
        
        MD_units_start = data.find("MD: [") + len("MD: [")
        MD_units_end = data.find("]", MD_units_start)
        MD_units_content = data[MD_units_start:MD_units_end]

        # Convert extracted data into lists
        PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
        PFC_number = len(PFC_units) * int(PFC_units[0] != '')
        
        MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
        MD_number = len(MD_units) * int(MD_units[0] != '')

        # Obtain the never-connected GC pairs:
        GC_threshold = np.ones((PFC_number + MD_number, PFC_number + MD_number))
        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                try:
                    # Load the GC data
                    path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                    GC_threshold *= np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)<threshold
                except:
                    continue

        # Skip sessions if all conections are below threshold:
        if np.sum(GC_threshold==0)==0:
            continue

        # Count connections
        connections[0]+=(PFC_number>0)
        connections[1]+=(PFC_number>0)*(MD_number>0)
        connections[2]+=(PFC_number>0)*(MD_number>0)
        connections[3]+=(MD_number>0)

        # Load GC though conditions  
        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                try:
                    # Load the GC data
                    path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                    GC = np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)
                    GC[GC_threshold==1]=-1 # set to -1 the pairs that are never connected (so later are ignored)

                    # Update GC_total_pairs based on PFC and MD counts and connections
                    if PFC_number > 1 and np.sum(GC[:PFC_number, :PFC_number]!=-1)>0:
                        # PFC->PFC
                        GC_total_pairs[i][j][0].append([np.mean(GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1]),
                                                    np.median(GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1])])
                        
                    if PFC_number > 1 and MD_number > 1 and np.sum(GC[PFC_number:, :PFC_number]!=-1)>0:
                        # MD->PFC
                        GC_total_pairs[i][j][1].append([np.mean(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1]),
                                                    np.median(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1])])
                        # PFC->MD
                        GC_total_pairs[i][j][2].append([np.mean(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1]),
                                                    np.median(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1])])
                        
                    if MD_number > 1 and np.sum(GC[PFC_number:, PFC_number:]!=-1)>0:
                        # MD->MD
                        GC_total_pairs[i][j][3].append([np.mean(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1]),
                                                    np.median(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1])])
                except:
                    continue 

    # join 2 defer conditions for context cue:
    GC_total_pairs[0][1:3] = [[GC_total_pairs[0][1][i]+GC_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]

    return GC_total_pairs, connections.astype('int')

def process_gc_data_thresholded(path_to_results, threshold):
    """
    Processes Granger Causality (GC) data, applying a threshold to exclude 
    consistently low connections and organizing GC values by alignment, condition, 
    and direction.

    Parameters:
        path_to_results (str): Path to the directory containing session data files.
        threshold (float): Threshold value for excluding connections with GC 
                           values below this threshold across all conditions.

    Returns:
        tuple:
            - GC_total_pairs (list): A 3D list containing GC values for alignments, 
              conditions, and directions, excluding below-threshold connections.
            - connections (numpy.ndarray): An array indicating the total number 
              of connections for ['PFC-PFC', 'MD-PFC', 'PFC-MD', 'MD-MD'].
    """

    # Get_valid session names
    sessions = [
        name for name in os.listdir(path_to_results)
        if os.path.isdir(os.path.join(path_to_results, name, 'ccue_aligned'))
        ]

    # Define alignments, conditions, and GC directions
    alignments = ['ccue_aligned', 'icue_aligned']
    conditions = ['lp', 'ld', 'rd', 'rp']
    GC_directions = ['PFC->PFC', 'MD->PFC', 'PFC->MD', 'MD->MD']

    # Initialize GC_total_pairs with empty lists
    GC_total_pairs = [[[[] for _ in GC_directions] for _ in conditions] for _ in alignments]

    # connections ['PFC-PFC', 'MD-PFC', 'PFC-MD', 'MD-MD']:
    connections = np.zeros(4)
    
    # Iterate over sessions, alignments and conditions to populate GC_total_pairs
    for session in sessions:
        # Load session data to get PFC and MD unit indices
        with open(f'{path_to_results}/{session}/{session}.txt', 'r') as file:
            data = file.read()

        # Extract PFC and MD unit counts
        PFC_units_start = data.find("PL: [") + len("PL: [")
        PFC_units_end = data.find("]", PFC_units_start)
        PFC_units_content = data[PFC_units_start:PFC_units_end]
        
        MD_units_start = data.find("MD: [") + len("MD: [")
        MD_units_end = data.find("]", MD_units_start)
        MD_units_content = data[MD_units_start:MD_units_end]

        # Convert extracted data into lists
        PFC_units = PFC_units_content.replace("'", "").replace(" ", "").split(",")
        PFC_number = len(PFC_units) * int(PFC_units[0] != '')
        
        MD_units = MD_units_content.replace("'", "").replace(" ", "").split(",")
        MD_number = len(MD_units) * int(MD_units[0] != '')

        # Obtain the never-connected GC pairs:
        GC_threshold = np.ones((PFC_number + MD_number, PFC_number + MD_number))
        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                try:
                    # Load the GC data
                    path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                    GC_threshold *= np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)<threshold
                except:
                    continue

        # Skip sessions if all conections are below threshold:
        if np.sum(GC_threshold==0)==0:
            continue

        # Count connections
        connections[0]+=(PFC_number>0)
        connections[1]+=(PFC_number>0)*(MD_number>0)
        connections[2]+=(PFC_number>0)*(MD_number>0)
        connections[3]+=(MD_number>0)

        # Load GC though conditions  
        for i, alignment in enumerate(alignments):
            for j, condition in enumerate(conditions):
                try:
                    # Load the GC data
                    path_GC = f'{path_to_results}/{session}/{alignment}/{condition}/GC_results_main.csv'
                    GC = np.loadtxt(path_GC).reshape(PFC_number + MD_number, PFC_number + MD_number)
                    GC[GC_threshold==1]=-1 # set to -1 the pairs that are never connected (so later are ignored)

                    # Update GC_total_pairs based on PFC and MD counts and connections
                    if PFC_number > 1 and np.sum(GC[:PFC_number, :PFC_number]!=-1)>0:
                        # PFC->PFC
                        GC_total_pairs[i][j][0].append((GC[:PFC_number, :PFC_number][GC[:PFC_number, :PFC_number]!=-1]).flatten())
                        
                    if PFC_number > 1 and MD_number > 1 and np.sum(GC[PFC_number:, :PFC_number]!=-1)>0:
                        # MD->PFC
                        GC_total_pairs[i][j][1].append(GC[PFC_number:, :PFC_number][GC[PFC_number:, :PFC_number]!=-1].flatten())
                        # PFC->MD

                        GC_total_pairs[i][j][2].append(GC[:PFC_number, PFC_number:][GC[:PFC_number, PFC_number:]!=-1].flatten())
                        
                    if MD_number > 1 and np.sum(GC[PFC_number:, PFC_number:]!=-1)>0:
                        # MD->MD
                        GC_total_pairs[i][j][3].append(GC[PFC_number:, PFC_number:][GC[PFC_number:, PFC_number:]!=-1].flatten())
                except:
                    continue 

    # join 2 defer conditions for context cue:
    GC_total_pairs[0][1:3] = [[GC_total_pairs[0][1][i]+GC_total_pairs[0][2][i] for i,_ in enumerate(GC_directions)]]

    return GC_total_pairs, connections.astype('int')

# Macro plots for GC (mean and median):

def GC_plot_violin(path_to_results):
    """
    Generates violin plots for Granger Causality (GC) data during context and instruction epochs.

    Args:
        path_to_results (str): Path to the directory containing the GC results.

    Returns:
        None: The function saves the violin plots as a PNG file and displays them.

    Notes:
        - The data is visualized for context-cue (ccue) and instruction-cue (icue) alignments.
        - Subplots represent GC links for specific brain region pairs and directions.
        - The plot includes legends for mean and median line styles.
    """
    
    # Import GC stats
    GC_total_pairs, connections = process_gc_data(path_to_results)
    
    # Define labels and colors
    condition_labels_ccue = ['defr', 'left prep', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15,6), dpi=300)
    plt.suptitle('Mean GC links during context epoch                                                                         Mean GC links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 2, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 1, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 2, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 1, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate violin plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('Mean GC')
        plt.xticks(np.arange(len(x_labels)), x_labels)
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        GC_list = [GC_total_pairs[alignment][j][direction] for j in range(len(x_labels))]

        # Make x-axis:
        if alignment ==0: # ccue
            xaxis = [1,0,2]
        else:# icue
            xaxis = [0,1,2,3]
        
        # Create violin plot
        plots = plt.violinplot(GC_list, xaxis, showmeans=True, showmedians=True, showextrema=False, points=1000)
        plt.ylim(0,5)  # Adjust y-axis limits for each subplot

        # Apply colors to the violin plots
        for pc, color in zip(plots['bodies'], color_scheme):
            pc.set_facecolor(color)
        plots['cmedians'].set_colors(color_scheme)
        plots['cmedians'].set_linestyle('dashed')

        plots['cmeans'].set_colors(color_scheme)
        plots['cmeans'].set_linestyle('solid')
    
    plt.tight_layout()

    # Adding legend for mean and median line styles
    mean_line = plt.Line2D([0], [0], color='black', linestyle='--', label='Mean')
    median_line = plt.Line2D([0], [0], color='black', linestyle='-', label='Median')
    plt.legend(handles=[mean_line, median_line], loc='upper center', ncol=2, bbox_to_anchor=(-1.5, -0.1))
    
    plt.savefig(f'{path_to_results}/GC_violin.png')
    plt.show()

def GC_plot_box_sessions(path_to_results, type, threshold):
    """
    Generates box plots for GC data across sessions, highlighting the effect of a given threshold.

    Args:
        path_to_results (str): Path to the directory containing the GC results.
        type (str): The type of GC value to visualize ('mean' or 'median').
        threshold (float): The threshold applied to session GC values.

    Returns:
        None: The function saves the box plots as a PNG file and displays them.

    Notes:
        - Uses the Wilcoxon signed-rank test for pairwise significance.
        - Subplots represent GC links for specific brain region pairs and directions.
        - Significant differences are annotated with p-values.
    """
        
    # Import GC stats
    GC_total_pairs, connections = process_gc_data_sessions_thresholded(path_to_results, threshold)

    # Set type
    type = 0 if type == 'mean' else 1
    
    # Define labels and colors
    condition_labels_ccue = ['left prep', 'defr', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)
    plt.suptitle('Mean GC links during context epoch                                                                         Mean GC links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('GC')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        GC_list = [np.array(GC_total_pairs[alignment][j][direction]) for j in range(len(x_labels))]

        # # Check normality assumption (Shapiro-Wilk test)
        # alpha=0.05
        # normality_results = [shapiro(group).pvalue for group in GC_list]
        # normality_passed = all(p > alpha for p in normality_results)
        # print(f"Normality test passed for alignment {alignment}, direction {direction}: {normality_passed}")

        # # Check homogeneity of variance assumption (Levene’s test)
        # if len(GC_list) > 1:  # Levene's test requires at least two groups
        #     levene_result = levene(*GC_list).pvalue
        #     homogeneity_passed = levene_result > alpha
        #     print(f"Levene’s test for homogeneity of variances passed for alignment {alignment}, direction {direction}: {homogeneity_passed}")

        # Make x-axis:
        if alignment == 0:  # ccue
            xaxis = [1, 0, 2]
        else:  # icue
            xaxis = [0, 1, 2, 3]
        
        # Create box plot
        for i in range(len(x_labels)):
            boxplot = plt.boxplot(GC_list[i][:,type], notch=False, bootstrap=5000, positions=[xaxis[i]], tick_labels=[x_labels[i]], manage_ticks=True, showfliers=False)
            # Set colors for each box plot component
            for component in ['boxes', 'medians', 'means']:
                plt.setp(boxplot[component], color=color_scheme[i])
            plt.plot(np.ones(len(GC_list[i][:,type]))*xaxis[i],GC_list[i][:,type], 'x', c=color_scheme[i], markersize=5)
        
        plt.xticks(ticks=xaxis, labels=x_labels)

        # Perform pairwise Kruskal-Wallis test for significance
        y_max = plt.gca().get_ylim()[1]

        for i in range(len(x_labels)):
            for j in range(i+1,len(x_labels)):
                dist=j-i-1                    
                # Perform the Wilcoxon test between the two groups
                result = sp.stats.wilcoxon(GC_list[i][type, :], GC_list[j][type, :])
                p_value = result.pvalue


                # Determine significance level for annotation:
                significance = ''
                if p_value < 0.001:
                    significance = '***'
                elif p_value < 0.01:
                    significance = '**'
                elif p_value < 0.05:
                    significance = '*'
                
                # Annotate significance if there's a significant difference
                if significance:
                    # Calculate the position for the line and annotation
                    x1, x2 = xaxis[i], xaxis[j]
                    plt.plot([x1, x1, x2, x2], [y_max*(1+dist/10), y_max*(1+(dist+0.25)/10), y_max*(1+(dist++0.25)/10), y_max*(1+dist/10)], color='black')
                    plt.text((x1 + x2) / 2, y_max*(1+(dist+0.2)/10), significance, ha='center', fontsize=13, color='black', weight = 'bold')
        plt.ylim(0.5, 4.5)
    
    # Adding legend for p-value significance levels
    plt.figtext(0.5, 0, '* p < 0.05; ** p < 0.01; *** p < 0.001', ha='left', va='center', fontsize=10)


    plt.tight_layout()
    plt.savefig(f'{path_to_results}/GC_boxplot_sessions.png')
    plt.show()

def GC_plot_box(path_to_results, threshold):
    """
    Generates box plots for GC data with pairwise statistical comparisons.

    Args:
        path_to_results (str): Path to the directory containing the GC results.
        threshold (float): Threshold applied to filter GC values.

    Returns:
        None: The function saves the box plots as a PNG file and displays them.

    Notes:
        - Uses the Mann-Whitney U test for pairwise significance.
        - Subplots represent GC links for specific brain region pairs and directions.
        - Significant differences are annotated with p-values.
    """
    
    # Import GC stats
    GC_total_pairs, connections = process_gc_data_thresholded(path_to_results, threshold)
    
    # Define labels and colors
    condition_labels_ccue = ['left prep', 'defr', 'right prep']
    colors_ccue = [plt.cm.tab10(0), plt.cm.tab10(7), plt.cm.tab10(1)]
    
    condition_labels_icue = ['left prep', 'left defr', 'right defr', 'right prep']
    colors_icue = [
        plt.cm.tab10(0),  # tab:blue
        (0.7, 0.85, 1.0), # fainter tab:blue
        (1.0, 0.85, 0.7), # fainter tab:orange
        plt.cm.tab10(1)   # tab:orange
    ]
    
    plt.figure(figsize=(15, 6), dpi=300)
    plt.suptitle('Mean GC links during context epoch                                                                         Mean GC links during instruction epoch')

    # Subplot configuration: each tuple contains (subplot_idx, alignment, direction, title, x_labels, color_scheme)
    subplot_configs = [
        (1, 0, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (2, 0, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (5, 0, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_ccue, colors_ccue),
        (6, 0, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_ccue, colors_ccue),
        (3, 1, 0, r'$\text{PL} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
        (4, 1, 3, r'$\text{MD} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (7, 1, 2, r'$\text{PL} \rightarrow \text{MD}$', condition_labels_icue, colors_icue),
        (8, 1, 1, r'$\text{MD} \rightarrow \text{PL}$', condition_labels_icue, colors_icue),
    ]
    
    # Generate box plots for each configuration
    for subplot_idx, alignment, direction, title, x_labels, color_scheme in subplot_configs:
        plt.subplot(2, 4, subplot_idx)
        plt.title(f'{title} n={connections[direction]}')
        plt.ylabel('GC')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # Extract data using [alignment][condition][direction] indexing
        GC_list = [np.concatenate(GC_total_pairs[alignment][j][direction]) for j in range(len(x_labels))]

        # # Check normality assumption (Shapiro-Wilk test)
        # alpha=0.05
        # normality_results = [shapiro(group).pvalue for group in GC_list]
        # normality_passed = all(p > alpha for p in normality_results)
        # print(f"Normality test passed for alignment {alignment}, direction {direction}: {normality_passed}")

        # # Check homogeneity of variance assumption (Levene’s test)
        # if len(GC_list) > 1:  # Levene's test requires at least two groups
        #     levene_result = levene(*GC_list).pvalue
        #     homogeneity_passed = levene_result > alpha
        #     print(f"Levene’s test for homogeneity of variances passed for alignment {alignment}, direction {direction}: {homogeneity_passed}")

        # Make x-axis:
        if alignment == 0:  # ccue
            xaxis = [1, 0, 2]
        else:  # icue
            xaxis = [0, 1, 2, 3]
        
        # Create box plot
        for i in range(len(x_labels)):
            boxplot = plt.boxplot(GC_list[i], notch=False, bootstrap=5000, positions=[xaxis[i]], tick_labels=[x_labels[i]], manage_ticks=True, showfliers=False)
            # Set colors for each box plot component
            for component in ['boxes', 'medians', 'means']:
                plt.setp(boxplot[component], color=color_scheme[i])
            plt.plot(np.ones(len(GC_list[i]))*xaxis[i],GC_list[i], 'x', c=color_scheme[i], markersize=5)
        
        plt.xticks(ticks=xaxis, labels=x_labels)

        # Perform pairwise Kruskal-Wallis test for significance
        y_max = plt.gca().get_ylim()[1]

        if alignment == 0:
            GC_list[1]=GC_list[1].reshape(-1, 2).mean(axis=1)

        for i in range(len(x_labels)):
            for j in range(i+1,len(x_labels)):
                dist=j-i-1                    
                # Perform the Wilcoxon test between the two groups
                result = sp.stats.mannwhitneyu(GC_list[i], GC_list[j])
                p_value = result.pvalue


                # Determine significance level for annotation:
                significance = ''
                if p_value < 0.001:
                    significance = '***'
                elif p_value < 0.01:
                    significance = '**'
                elif p_value < 0.05:
                    significance = '*'
                
                # Annotate significance if there's a significant difference
                if significance:
                    # Calculate the position for the line and annotation
                    x1, x2 = xaxis[i], xaxis[j]
                    plt.plot([x1, x1, x2, x2], [y_max*(1+dist/10), y_max*(1+(dist+0.25)/10), y_max*(1+(dist++0.25)/10), y_max*(1+dist/10)], color='black')
                    plt.text((x1 + x2) / 2, y_max*(1+(dist+0.2)/10), significance, ha='center', fontsize=13, color='black', weight = 'bold')


        plt.ylim(0.5, 4.5)
    # Adding legend for p-value significance levels
    plt.figtext(0.5, 0, '* p < 0.05; ** p < 0.01; *** p < 0.001', ha='left', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{path_to_results}/GC_boxplot.png')
    plt.show()
