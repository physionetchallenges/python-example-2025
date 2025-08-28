#!/usr/bin/env python

# Do *not* edit this script.
# These are helper functions that you can use with your code.
# Check the example code to see how to use these functions in your code.

import hashlib
import numpy as np
import os
import scipy as sp
import sklearn
import sys
import wfdb

from collections import defaultdict

### Challenge variables
age_string = '# Age:'
sex_string = '# Sex:'
source_string = '# Source:'
label_string = '# Chagas label:'
probability_string = '# Chagas probability:'

### Challenge data I/O functions

# Find the records in a folder and its subfolders.
def find_records(folder, file_extension='.hea'):
    records = set()
    for root, directories, files in os.walk(folder):
        for file in files:
            extension = os.path.splitext(file)[1]
            if extension == file_extension:
                record = os.path.relpath(os.path.join(root, file), folder)[:-len(file_extension)]
                records.add(record)
    records = sorted(records)
    return records

# Load the binary label for a record.
def load_label(record):
    header = load_header(record)
    label = get_label(header)
    return label

# Get the binary label from a WFDB header or a similar string.
def get_label(string, allow_missing=False):
    label, has_label = get_variable(string, label_string)
    if not has_label and not allow_missing:
        raise Exception('No label is available: are you trying to load the labels from the held-out data?')
    label = sanitize_boolean_value(label)
    return label

# Load the probability of a positive label for a record.
def load_probability(record):
    header = load_header(record)
    label = get_probability(header)
    return label

# Get the probability of a positive label from a WFDB header or a similar string.
def get_probability(string, allow_missing=False):
    probability, has_probability = get_variable(string, probability_string)
    if not has_probability and not allow_missing:
        raise Exception('No probability is available: are you trying to load the labels from the held-out data?')
    probability = sanitize_scalar_value(probability)
    return probability

# Save the model outputs for a record.
def save_outputs(output_file, record_name, label, probability):
    output_string = f'{record_name}\n{label_string} {label}\n{probability_string} {probability}\n'
    save_text(output_file, output_string)
    return output_string

# Load a text file as a string.
def load_text(filename):
    with open(filename, 'r') as f:
        string = f.read()
    return string

# Save a string as a text file.
def save_text(filename, string):
    with open(filename, 'w') as f:
        f.write(string)

# Get a variable from a string.
def get_variable(string, variable_name):
    variable = None
    has_variable = False
    for l in string.split('\n'):
        if l.startswith(variable_name):
            variable = l[len(variable_name):].strip()
            has_variable = True
    return variable, has_variable

# Load the age from a record.
def load_age(record):
    header = load_header(record)
    age = get_age(header)
    return age

# Get the age from a WFDB header or a similar string.
def get_age(string):
    age, has_age = get_variable(string, age_string)
    if is_number(age):
        age = float(age)
    return age

# Load the sex from a record.
def load_sex(record):
    header = load_header(record)
    sex = get_sex(header)
    return sex

# Get the sex from a WFDB header or a similar string.
def get_sex(string):
    sex, has_sex = get_variable(string, sex_string)
    return sex

# Load the sex from a record.
def load_source(record):
    header = load_header(record)
    source = get_source(header)
    return source

# Get the source from a WFDB header or a similar string.
def get_source(string):
    source, has_source = get_variable(string, source_string)
    return source

# Normalize the channel names.
def normalize_names(names_ref, names_est):
    tmp = list()
    for a in names_est:
        for b in names_ref:
            if a.casefold() == b.casefold():
                tmp.append(b)
                break
    return tmp

# Reorder channels in signal.
def reorder_signal(input_signal, input_channels, output_channels):
    # Do not allow repeated channels with potentially different values in a signal.
    assert(len(set(input_channels)) == len(input_channels))
    assert(len(set(output_channels)) == len(output_channels))

    if input_channels == output_channels:
        output_signal = input_signal
    else:
        output_channels = normalize_names(input_channels, output_channels)

        input_signal = np.asarray(input_signal)
        num_samples = np.shape(input_signal)[0]
        num_channels = len(output_channels)
        data_type = input_signal.dtype

        output_signal = np.zeros((num_samples, num_channels), dtype=data_type)
        for i, output_channel in enumerate(output_channels):
            for j, input_channel in enumerate(input_channels):
                if input_channel == output_channel:
                    output_signal[:, i] = input_signal[:, j]

    return output_signal

### WFDB functions

# Load the header for a record.
def load_header(record):
    header_file = get_header_file(record)
    header = load_text(header_file)
    return header

# Get the header file for a record.
def get_header_file(record):
    root, ext = os.path.splitext(record)
    if not ext == '.hea':
        header_file = record + '.hea'
    else:
        header_file = record
    return header_file

# Load the signals for a record.
def load_signals(record):
    signal, fields = wfdb.rdsamp(record)
    return signal, fields

# Get the signal files for a record.
def get_signal_files(record):
    header_file = get_header_file(record)
    header = load_header(record)
    path = os.path.dirname(record)

    signal_files = set()
    for i, l in enumerate(header.split('\n')):
        arrs = [arr.strip() for arr in l.split(' ')]
        if i == 0:
            num_signals = int(arrs[1])
        elif i <= num_signals:
            signal_file = os.path.join(path, arrs[0])
            signal_files.add(signal_file)
        else:
            break

    return signal_files

# Get the record name from a header file.
def get_record_name(string):
    value = string.split('\n')[0].split(' ')[0].split('/')[0].strip()
    return value

# Get the number of signals from a header file.
def get_num_signals(string):
    value = string.split('\n')[0].split(' ')[1].strip()
    if is_integer(value):
        value = int(value)
    else:
        value = None
    return value

# Get the sampling frequency from a header file.
def get_sampling_frequency(string):
    value = string.split('\n')[0].split(' ')[2].split('/')[0].strip()
    if is_number(value):
        value = float(value)
    else:
        value = None
    return value

# Get the number of samples from a header file.
def get_num_samples(string):
    value = string.split('\n')[0].split(' ')[3].strip()
    if is_integer(value):
        value = int(value)
    else:
        value = None
    return value

# Get the signal names from a header file.
def get_signal_names(string):
    num_signals = get_num_signals(string)
    values = list()
    for i, l in enumerate(string.split('\n')):
        if 1 <= i <= num_signals:
            value = l.split(' ')[8]
            values.append(value)
    return values

### Evaluation functions

# Compute the Challenge score.
def compute_challenge_score(labels, outputs, fraction_capacity=0.05, tie_tol=0.0, **kwargs):
    """
    Exact expected TPR under uniform random tie-breaking at the capacity cutoff.

    Parameters
    ----------
    labels : array-like of shape (n,)
        Binary labels, expected to be 0/1 (other values are treated as not-equal to 1.0).
    outputs : array-like of shape (n,)
        Scores used for ranking (higher is better).
    fraction_capacity : float, default=0.05
        Fraction of instances to select. Capacity C = floor(fraction_capacity * n).
    tie_tol : float, default=0.0
        Two scores s1, s2 are considered tied if |s1 - s2| <= tie_tol.
        Use 0.0 to require exact equality, or a small tolerance (e.g., 1e-12) if desired.
    **kwargs : additional keyword arguments (ignored). Included for compatibility with previous version.

    Returns
    -------
    tpr : float
        Expected true positive rate over uniform random tie-breaking.
        Returns NaN if there are no positive labels.
    """
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)
    assert labels.shape == outputs.shape

    n = labels.size
    capacity = int(np.floor(fraction_capacity * n))
    total_positives = float(np.sum(labels == 1.0))

    # Handle degenerate cases first
    if total_positives == 0.0:
        return float('nan')           # undefined TPR if no positives
    if capacity <= 0:
        return 0.0
    if capacity >= n:
        return 1.0                    # everything selected; TP = P

    # Sort by score descending (stable so equal scores remain contiguous)
    order = np.argsort(outputs, kind='mergesort')[::-1]
    scores_sorted = outputs[order]
    labels_sorted = labels[order]

    # If the boundary between included/excluded does not split a tie, deterministic case
    v_incl = scores_sorted[capacity-1]
    v_excl = scores_sorted[capacity]
    if not np.isclose(v_incl, v_excl, atol=tie_tol):
        tp = float(np.sum(labels_sorted[:capacity] == 1.0))
        return tp / total_positives

    # Tie is split at the boundary: find the contiguous tie-block [start, end)
    tie_mask = np.isclose(scores_sorted, v_incl, atol=tie_tol)
    tie_idxs = np.where(tie_mask)[0]          # contiguous because scores_sorted is sorted
    start = int(tie_idxs[0])
    end = int(tie_idxs[-1]) + 1               # exclusive
    g = end - start                           # group size
    m = capacity - start                      # number we must take from this group (0 < m < g)

    # Deterministic contributions (strictly above the tie block)
    pos_before = float(np.sum(labels_sorted[:start] == 1.0))

    # Tie-block composition
    k = float(np.sum(labels_sorted[start:end] == 1.0))   # positives in tie block

    # Exact expectation via Hypergeometric: E[TP_from_tie] = m * (k/g)
    expected_tp = pos_before + (m * (k / g))

    return expected_tp / total_positives

def compute_auc(labels, outputs):
    import sklearn
    import sklearn.metrics

    auroc = sklearn.metrics.roc_auc_score(labels, outputs, average='macro', sample_weight=None, max_fpr=None, multi_class='raise', labels=None)
    auprc = sklearn.metrics.average_precision_score(labels, outputs, average='macro', pos_label=1, sample_weight=None)

    return auroc, auprc

# Compute accuracy.
def compute_accuracy(labels, outputs):
    from sklearn.metrics import accuracy_score

    accuracy = accuracy_score(labels, outputs, normalize=True, sample_weight=None)

    return accuracy

# Compute F-measure.
def compute_f_measure(labels, outputs):
    from sklearn.metrics import f1_score

    f_measure = f1_score(labels, outputs, pos_label=1, average='binary')

    return f_measure

### Other helper functions

# Remove any single or double quotes; parentheses, braces, and brackets (for singleton arrays); and spaces and tabs from a string.
def remove_extra_characters(x):
    x = str(x)
    x = x.replace('"', '').replace("'", "")
    x = x.replace('(', '').replace(')', '').replace('[', '').replace(']', '').replace('{', '').replace('}', '')
    x = x.replace(' ', '').replace('\t', '')
    x = x.strip()
    return x

# Check if a variable is a number or represents a number.
def is_number(x):
    try:
        float(x)
        return True
    except (ValueError, TypeError):
        return False

# Check if a variable is an integer or represents an integer.
def is_integer(x):
    if is_number(x):
        return float(x).is_integer()
    else:
        return False

# Check if a variable is a finite number or represents a finite number.
def is_finite_number(x):
    if is_number(x):
        return np.isfinite(float(x))
    else:
        return False

# Check if a variable is a NaN, i.e., not a number, or represents a NaN.
def is_nan(x):
    if is_number(x):
        return np.isnan(float(x))
    else:
        return False

# Check if a variable is a boolean or represents a boolean.
def is_boolean(x):
    if (is_number(x) and float(x)==0) or (remove_extra_characters(x).casefold() in ('false', 'f', 'no', 'n')):
        return True
    elif (is_number(x) and float(x)==1) or (remove_extra_characters(x).casefold() in ('true', 't', 'yes', 'y')):
        return True
    else:
        return False

# Sanitize integer values.
def sanitize_integer_value(x):
    x = remove_extra_characters(x)
    if is_integer(x):
        return int(float(x))
    else:
        return float('nan')

# Sanitize scalar values.
def sanitize_scalar_value(x):
    x = remove_extra_characters(x)
    if is_number(x):
        return float(x)
    else:
        return float('nan')

# Sanitize boolean values.
def sanitize_boolean_value(x):
    x = remove_extra_characters(x)
    if (is_number(x) and float(x)==0) or (remove_extra_characters(x).casefold() in ('false', 'f', 'no', 'n')):
        return 0
    elif (is_number(x) and float(x)==1) or (remove_extra_characters(x).casefold() in ('true', 't', 'yes', 'y')):
        return 1
    else:
        return float('nan')