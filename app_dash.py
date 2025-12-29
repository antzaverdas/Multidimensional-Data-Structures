import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numpy import zeros, stack, array, empty
from random import shuffle
from itertools import combinations
from copy import deepcopy
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import time
import plotly.graph_objects as go
import nltk
from rtree import index
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# Download NLTK stopwords
nltk.download('stopwords')

### Helper Functions
def letter_normalization(letter):
    return ord(letter.upper()) - 65

def display_results(results_list):
    sorted_list = sorted(results_list, key=lambda x: x["surname"])
    formatted_results = []
    for result in sorted_list:
        formatted_results.append(f"Surname: {result['surname']}<br>Awards: {result['awards']}<br>Education: {result['education']}")
    return formatted_results


# k-shingle and one hot encoding
def kshingle(text, k):
    return set(text[i:i+k] for i in range(len(text) - k + 1))

def one_hot_encoding(vocab, sent):
    one_hot = zeros(len(vocab), dtype=int)
    for i, sh in enumerate(vocab):
        if sh in sent:
            one_hot[i] = 1
    return one_hot

# Jaccard similarity
def jaccard_binary(x, y):
    intersection = np.logical_and(x, y)
    union = np.logical_or(x, y)
    return round(intersection.sum() / float(union.sum()), 3)

# MinHash class
class MinHash:
    def __init__(self, one_hot_matrix, nfuncs):
        self.one_hot_matrix = one_hot_matrix
        self.shape = one_hot_matrix.shape
        self.nfuncs = nfuncs
        self.functions = self.build_functions(nfuncs)
        self.sign_matrix = self._signature_matrix()

    def _hash(self):
        hash_indices = list(range(1, self.shape[0] + 1))
        shuffle(hash_indices)
        return hash_indices

    def build_functions(self, nfuncs):
        return [self._hash() for _ in range(nfuncs)]

    def _signature_matrix(self):
        sign_matrix = empty((self.nfuncs, self.shape[1]), dtype=int)
        for i, func in enumerate(self.functions):
            perm_sign = zeros(self.shape[1])
            j = 1
            while (perm_sign == 0).any():
                idx = func.index(j)
                row = self.one_hot_matrix[idx]
                mask = (perm_sign == 0) & (row == 1)
                perm_sign[mask] = j
                j += 1
            sign_matrix[i] = perm_sign
        return deepcopy(sign_matrix)

# LSH class
class LSH:
    def __init__(self, nfuncs, bands):
        self.nfuncs = nfuncs
        self.bands = bands
        self.hash_tables = []
        self.num_buckets = None
        self.hash_method = None

    def partition_into_bands(self, sm):
        assert sm.shape[0] % self.bands == 0
        r = sm.shape[0] // self.bands
        return array([sm[i:i+r] for i in range(0, sm.shape[0], r)])

    def fit(self, data, num_buckets):
        self.num_buckets = num_buckets
        self.hash_method = MinHash(data, nfuncs=self.nfuncs)
        sign_matrix = self.hash_method._signature_matrix()
        bands = self.partition_into_bands(sign_matrix)
        for band in bands:
            hash_table = [set() for _ in range(self.num_buckets)]
            for j, column in enumerate(band.T):
                hash_value = hash(tuple(column)) % self.num_buckets
                hash_table[hash_value].add(j)
            self.hash_tables.append(hash_table)
        return self

    def _get_candidates(self):
        candidates = [set() for _ in range(self.num_buckets)]
        for hash_table in self.hash_tables:
            for i, bucket in enumerate(hash_table):
                if len(bucket) > 1:
                    candidates[i].update(combinations(bucket, 2))
        return candidates

    def neighbors(self, similar, dist_func):
        cands = set().union(*self._get_candidates())
        actual_neighbors = {}
        for c1, c2 in cands:
            sim = dist_func(self.hash_method.one_hot_matrix[:, c1], self.hash_method.one_hot_matrix[:, c2])
            if sim >= similar:
                actual_neighbors[c1, c2] = sim
        return actual_neighbors

# KDTree class
class Node:
    def __init__(self, point, axis):
        self.point = point
        self.left = None
        self.right = None
        self.axis = axis

class KDTree:
    def __init__(self):
        self.root = None

    def build(self, points, depth=0):
        if not points:
            return None
        axis = depth % 2
        points.sort(key=lambda x: x[axis])
        median = len(points) // 2
        node = Node(points[median], axis)
        node.left = self.build(points[:median], depth + 1)
        node.right = self.build(points[median + 1:], depth + 1)
        return node

    def insert(self, point):
        self.root = self._insert(self.root, point)

    def _insert(self, root, point, depth=0):
        if root is None:
            return Node(point, depth % 2)
        if point == root.point:
            return root
        if point[root.axis] < root.point[root.axis]:
            root.left = self._insert(root.left, point, depth + 1)
        else:
            root.right = self._insert(root.right, point, depth + 1)
        return root

    def query(self, rect, node=None):
        if node is None:
            node = self.root
        if node is None:
            return []
        x1, y1, x2, y2 = rect
        results = []
        if x1 <= node.point[0] <= x2 and y1 <= node.point[1] <= y2:
            results.append(node.point)
        if node.left and (node.axis == 1 or x1 <= node.point[0]):
            results.extend(self.query(rect, node.left))
        if node.right and (node.axis == 1 or x2 >= node.point[0]):
            results.extend(self.query(rect, node.right))
        return results

def build_kdtree():
    points = []
    for i in range(len(df)):
        x = letter_normalization(df.iloc[i]['surname'][0])
        y = df.iloc[i]['awards']
        points.append((x, y, i))
    kdtree = KDTree()
    kdtree.root = kdtree.build(points)
    return kdtree

def query_kdtree(kdtree, min_letter, max_letter, num_awards):
    min_letter = letter_normalization(min_letter)
    max_letter = letter_normalization(max_letter)
    rectangle = (min_letter, num_awards, max_letter, float('inf'))
    query_results = kdtree.query(rectangle)
    final_results = []
    for result in query_results:
        index = result[2]
        if index < len(df):
            surname = df.iloc[index]['surname']
            awards = df.iloc[index]['awards']
            education = df.iloc[index]['education']
            final_results.append({"surname": surname, "awards": awards, "education": education})
    return final_results

# QuadTree classes
class Point:
    def __init__(self, x, y, data=None):
        self.x = x
        self.y = y
        self.data = data

class Rect:
    def __init__(self, cx, cy, w, h):
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.west_edge = cx - w/2
        self.east_edge = cx + w/2
        self.north_edge = cy - h/2
        self.south_edge = cy + h/2

    def contains(self, point):
        return (self.west_edge <= point.x <= self.east_edge and
                self.north_edge <= point.y <= self.south_edge)

    def intersects(self, other):
        return not (other.west_edge > self.east_edge or
                    other.east_edge < self.west_edge or
                    other.north_edge > self.south_edge or
                    other.south_edge < self.north_edge)

class QuadTree:
    def __init__(self, boundary, max_points=4, depth=0):
        self.boundary = boundary
        self.max_points = max_points
        self.points = []
        self.depth = depth
        self.divided = False
        self.sw = None
        self.se = None
        self.ne = None
        self.nw = None

    def divide(self):
        cx, cy = self.boundary.cx, self.boundary.cy
        w, h = self.boundary.w / 2, self.boundary.h / 2
        self.nw = QuadTree(Rect(cx - w/2, cy - h/2, w, h), self.max_points, self.depth + 1)
        self.ne = QuadTree(Rect(cx + w/2, cy - h/2, w, h), self.max_points, self.depth + 1)
        self.se = QuadTree(Rect(cx + w/2, cy + h/2, w, h), self.max_points, self.depth + 1)
        self.sw = QuadTree(Rect(cx - w/2, cy + h/2, w, h), self.max_points, self.depth + 1)
        self.divided = True

    def insert(self, point):
        if not self.boundary.contains(point):
            return False
        if len(self.points) < self.max_points:
            self.points.append(point)
            return True
        if not self.divided:
            self.divide()
        return (self.ne.insert(point) or
                self.nw.insert(point) or
                self.se.insert(point) or
                self.sw.insert(point))

    def query(self, boundary, found_points):
        if not self.boundary.intersects(boundary):
            return False
        for point in self.points:
            if boundary.contains(point):
                found_points.append(point)
        if self.divided:
            self.nw.query(boundary, found_points)
            self.ne.query(boundary, found_points)
            self.se.query(boundary, found_points)
            self.sw.query(boundary, found_points)
        return found_points

def read_data():
    points = []
    for i in range(len(df)):
        x = letter_normalization(df.iloc[i]['surname'][0])
        y = df.iloc[i]['awards']
        data = (df.iloc[i]['surname'], df.iloc[i]['awards'], df.iloc[i]['education'])
        points.append((x, y, data))
    return points

def build_quad_tree():
    points = read_data()
    point_objects = [Point(x, y, data) for x, y, data in points]
    max_x = max(point[0] for point in points)
    max_y = max(point[1] for point in points)
    boundary = Rect(max_x / 2, max_y / 2, max_x, max_y)
    qt = QuadTree(boundary, 4)
    for point in point_objects:
        qt.insert(point)
    return qt

def query_quad_tree(tree, min_letter, max_letter, num_awards):
    min_letter = letter_normalization(min_letter)
    max_letter = letter_normalization(max_letter)
    points = read_data()
    max_awards = max(point[1] for point in points)
    center_x = (min_letter + max_letter) / 2
    center_y = (num_awards + max_awards) / 2
    width = max_letter - min_letter
    height = max_awards - num_awards
    search_boundary = Rect(center_x, center_y, width, height)
    matches = tree.query(search_boundary, [])
    query_results = []
    for match in matches:
        surname, awards, education = match.data
        query_results.append({"surname": surname, "awards": awards, "education": education})
    return query_results

# RTree class
class RTree:
    def __init__(self):
        self.idx = index.Index()
        self.data_list = []

    def insert(self, item_id, item, x, y):
        self.idx.insert(item_id, (x, y, x, y))
        self.data_list.append(item)

    def search(self, query_bbox):
        return list(self.idx.intersection(query_bbox))

def build_rtree():
    rtree = RTree()
    for i in range(len(df)):
        x = letter_normalization(df.iloc[i]['surname'][0])
        y = df.iloc[i]['awards']
        data = (df.iloc[i]['surname'], df.iloc[i]['awards'], df.iloc[i]['education'])
        rtree.insert(i, data, x, y)
    return rtree

def query_rtree(rtree, min_letter, max_letter, num_awards):
    min_letter = letter_normalization(min_letter)
    max_letter = letter_normalization(max_letter)
    query_bbox = (min_letter, num_awards, max_letter, float('inf'))
    matches = rtree.search(query_bbox)
    query_results = []
    for match in matches:
        surname, awards, education = rtree.data_list[match]
        query_results.append({"surname": surname, "awards": awards, "education": education})
    return query_results

# RangeTree classes
class Node1D:
    def __init__(self, y, i_list):
        self.y = y
        self.i_list = i_list
        self.left = None
        self.right = None
        self.height = 1

    def merge_i_list(self, i_list):
        self.i_list.extend(i_list)
        self.i_list = list(set(self.i_list))

class RangeTree1D:
    def __init__(self, points):
        self.root = self.build(points)

    def insert(self, root, y, i):
        if not root:
            return Node1D(y, [i])
        if y == root.y:
            root.merge_i_list([i])
        elif y < root.y:
            root.left = self.insert(root.left, y, i)
        else:
            root.right = self.insert(root.right, y, i)
        root.height = 1 + max(self.get_height(root.left), self.get_height(root.right))
        balance = self.get_balance(root)
        if balance > 1:
            if y > root.left.y:
                root.left = self.left_rotate(root.left)
            return self.right_rotate(root)
        if balance < -1:
            if y < root.right.y:
                root.right = self.right_rotate(root.right)
            return self.left_rotate(root)
        return root

    def build(self, points):
        root = None
        for _, y, i in points:
            root = self.insert(root, y, i)
        return root

    def get_height(self, node):
        if not node:
            return 0
        return node.height

    def get_balance(self, node):
        if not node:
            return 0
        return self.get_height(node.left) - self.get_height(node.right)

    def right_rotate(self, y):
        x = y.left
        T3 = x.right
        x.right = y
        y.left = T3
        y.height = max(self.get_height(y.left), self.get_height(y.right)) + 1
        x.height = max(self.get_height(x.left), self.get_height(x.right)) + 1
        return x

    def left_rotate(self, x):
        y = x.right
        T2 = y.left
        y.left = x
        x.right = T2
        x.height = max(self.get_height(x.left), self.get_height(x.right)) + 1
        y.height = max(self.get_height(y.left), self.get_height(y.right)) + 1
        return y

    def query(self, node, y1, y2, result):
        if not node:
            return
        if y1 <= node.y <= y2:
            for i in node.i_list:
                result.append((node.y, i))
        if y1 < node.y:
            self.query(node.left, y1, y2, result)
        if y2 > node.y:
            self.query(node.right, y1, y2, result)

class Node2D:
    def __init__(self, x, points):
        self.x = x
        self.y_tree = RangeTree1D(points)
        self.left = None
        self.right = None
        self.height = 1

    def merge_point(self, y, i):
        self.y_tree.insert(self.y_tree.root, y, i)

class RangeTree2D:
    def __init__(self, points):
        self.root = self.build(points)

    def insert(self, root, x, y, i, points):
        if not root:
            return Node2D(x, [(x, y, i)])
        if x == root.x:
            root.y_tree.root = root.y_tree.insert(root.y_tree.root, y, i)
        elif x < root.x:
            root.left = self.insert(root.left, x, y, i, [(x, y, i)])
        else:
            root.right = self.insert(root.right, x, y, i, [(x, y, i)])
        root.height = 1 + max(self.get_height(root.left), self.get_height(root.right))
        balance = self.get_balance(root)
        if balance > 1:
            if x > root.left.x:
                root.left = self.left_rotate(root.left)
            return self.right_rotate(root)
        if balance < -1:
            if x < root.right.x:
                root.right = self.right_rotate(root.right)
            return self.left_rotate(root)
        return root

    def build(self, points):
        root = None
        for point in points:
            x, y, i = point
            root = self.insert(root, x, y, i, [point])
        return root

    def get_height(self, node):
        if not node:
            return 0
        return node.height

    def get_balance(self, node):
        if not node:
            return 0
        return self.get_height(node.left) - self.get_height(node.right)

    def right_rotate(self, y):
        x = y.left
        T3 = x.right
        x.right = y
        y.left = T3
        y.height = max(self.get_height(y.left), self.get_height(y.right)) + 1
        x.height = max(self.get_height(x.left), self.get_height(x.right)) + 1
        return x

    def left_rotate(self, x):
        y = x.right
        T2 = y.left
        y.left = x
        x.right = T2
        x.height = max(self.get_height(x.left), self.get_height(x.right)) + 1
        y.height = max(self.get_height(y.left), self.get_height(y.right)) + 1
        return y

    def query(self, node, x1, x2, y1, y2, result):
        if not node:
            return
        if x1 <= node.x <= x2:
            y_result = []
            node.y_tree.query(node.y_tree.root, y1, y2, y_result)
            for y, i in y_result:
                result.append((node.x, y, i))
        if x1 < node.x:
            self.query(node.left, x1, x2, y1, y2, result)
        if x2 > node.x:
            self.query(node.right, x1, x2, y1, y2, result)

def build_range_tree():
    points = []
    for i in range(len(df)):
        x = letter_normalization(df.iloc[i]['surname'][0])
        y = df.iloc[i]['awards']
        points.append((x, y, i))
    range_tree = RangeTree2D(points)
    return range_tree

def query_range_tree(range_tree, min_letter, max_letter, num_awards):
    min_letter = letter_normalization(min_letter)
    max_letter = letter_normalization(max_letter)
    x_range = (min_letter, max_letter)
    y_range = (num_awards, float('inf'))
    query_results = []
    range_tree.query(range_tree.root, x_range[0], x_range[1], y_range[0], y_range[1], query_results)
    final_results = []
    for result in query_results:
        index = result[2]
        surname = df.iloc[index]['surname']
        awards = df.iloc[index]['awards']
        education = df.iloc[index]['education']
        final_results.append({"surname": surname, "awards": awards, "education": education})
    return final_results

# LSH tests and data processing functions
def lsh_test(lst, threshold, buc):
    n_func = 20 if buc > 300 else 10
    lst = sorted(lst, key=lambda x: x["surname"])
    df = pd.DataFrame(lst)
    stemming_and_stopwords(df)
    data = df['education'].to_list()
    vocabulary = set().union(*[kshingle(sent, 2) for sent in data])
    one_hot_matrix = stack([one_hot_encoding(vocabulary, sent) for sent in data]).T
    lsh = LSH(n_func, 5).fit(one_hot_matrix, buc)
    actual_neighbors = lsh.neighbors(threshold, jaccard_binary)
    result_summary = []
    for i, key in enumerate(sorted(actual_neighbors, key=actual_neighbors.get), 1):
        result_summary.append(f"{i}. Similarity: {round(actual_neighbors[key] * 100, 2)}%")
        result_summary.append(display_results([lst[key[0]], lst[key[1]]]))
    return result_summary

def stemming_and_stopwords(df):
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    df['education'] = df['education'].apply(lambda doc: ' '.join(
        [stemmer.stem(w) for w in doc.split() if w not in stop_words and w.isalnum()]))
    df['education'] = df['education'].str.replace(r'\d+', '', regex=True).str.replace(r'[()]', '', regex=True)

def main_app(lsh_threshold=0.5, min_letter='A', max_letter='L', num_awards=4, user_choice=1):
    results = []
    if user_choice == 1:
        k_d_tree = build_kdtree()
        results = query_kdtree(k_d_tree, min_letter, max_letter, num_awards)
    elif user_choice == 2:
        quad_tree = build_quad_tree()
        results = query_quad_tree(quad_tree, min_letter, max_letter, num_awards)
    elif user_choice == 3:
        range_tree = build_range_tree()
        results = query_range_tree(range_tree, min_letter, max_letter, num_awards)
    elif user_choice == 4:
        rtree = build_rtree()
        results = query_rtree(rtree, min_letter, max_letter, num_awards)
    if results:
        n_buckets = len(results) * 2
        return lsh_test(results, lsh_threshold, n_buckets)
    else:
        return "No results found for these inputs."

def measure_times(num_iterations=1000):
    elapsed_times = {'KD-tree': [], 'Quad Tree': [], 'Range Tree': [], 'R-tree': []}
    
    for i in range(num_iterations):
        for tree_type, method in enumerate(['KD-tree', 'Quad Tree', 'Range Tree', 'R-tree'], start=1):
            start_time = time.time()
            main_app(0.4, 'A', 'G', 4, tree_type)
            elapsed_times[method].append(time.time() - start_time)
    
    return elapsed_times

# Load data and filter
df = pd.read_csv("data.csv")
df = df[(df['Publications'] > 100) & (df['Publications'] < 200)]

# Dash Application
app = dash.Dash(__name__)

app.layout = html.Div(style={'backgroundColor': '#001f3f', 'color': 'white', 'fontFamily': 'Arial, sans-serif'}, children=[
    html.H1("Tree Structure Selection and Analysis", style={'textAlign': 'center', 'color': 'white'}),

    html.Div([
    html.Label("Select type of tree", style={'color': 'white'}),
        dcc.Dropdown(
            id='tree-selector',
            options=[
                {'label': 'KD-tree', 'value': 1},
                {'label': 'Quad Tree', 'value': 2},
                {'label': 'Range Tree', 'value': 3},
                {'label': 'R-tree', 'value': 4}
            ],
            className='dropdown-class',
            style={
                'backgroundColor': '#001f3f',
                'color': 'white',
                'max-width': '8rem'
            }
        ),
        html.Button("Show Results", id="show-results-button", n_clicks=0),
    ]),


    dcc.Loading(
        id="loading-results",
        type="default",
        children=[
            html.Div(id="results-display", style={'whiteSpace': 'pre-line', 'marginTop': '20px', 'backgroundColor': '#003366', 'padding': '15px', 'borderRadius': '10px'})
        ]
    ),

    html.Hr(style={'borderColor': '#007acc'}),

    html.Button("Visualize All Trees", id="visualize-all-button", n_clicks=0),

    dcc.Loading(
        id="loading-visualize",
        type="default",
        children=[
            dcc.Graph(id="elapsed-times-graph")
        ]
    )
])

@app.callback(
    Output('results-display', 'children'),
    Input('show-results-button', 'n_clicks'),
    Input('tree-selector', 'value')
)
def display_tree_results(n_clicks, tree_type):
    if n_clicks > 0:
        # Run the application with the selected tree type
        results_summary = main_app(0.5, 'A', 'L', 4, tree_type)
        
        formatted_results = []
        for result in results_summary:
            if isinstance(result, str):
                # Replace <br> with newlines and add bold formatting
                formatted_result = result.replace('<br>', '\n').replace('Similarity:', '**Similarity:**').replace('Surname:', '**Surname:**').replace('Awards:', '**Awards:**').replace('Education:', '**Education:**')
            else:
                # Join list elements with newline and format
                formatted_result = "\n".join(result).replace('<br>', '\n').replace('Similarity:', '**Similarity:**').replace('Surname:', '**Surname:**').replace('Awards:', '**Awards:**').replace('Education:', '**Education:**')
            
            formatted_results.append(formatted_result)
        
        # Combine all results with double newlines for spacing
        formatted_results_str = "\n\n".join(formatted_results)
        
        # Return as Markdown
        return dcc.Markdown(formatted_results_str, style={'color': 'white'})

    return ""


@app.callback(
    Output('elapsed-times-graph', 'figure'),
    Input('visualize-all-button', 'n_clicks')
)
def visualize_all_trees(n_clicks):
    if n_clicks > 0:
        # Measure elapsed times for all tree types
        elapsed_times = measure_times()

        # Create plot
        fig = go.Figure()
        for method, times in elapsed_times.items():
            fig.add_trace(go.Scatter(x=list(range(1, 101)), y=times, mode='lines+markers', name=method))
        
        fig.update_layout(title='Elapsed Times by Method', xaxis_title='Iteration', yaxis_title='Time (seconds)', template='plotly_dark')
        return fig

    return {}

if __name__ == '__main__':
    app.run_server(debug=True)