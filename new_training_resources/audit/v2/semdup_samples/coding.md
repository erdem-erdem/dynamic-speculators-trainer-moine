# Same-meaning candidate pairs — coding

Top-1 neighbour inside the domain, sampled per cosine bin (Qwen3-Embedding-0.6B, `_dedup_text`).
Decide per domain: the lowest bin where pairs are still 'the same prompt' = the threshold.

## cosine 0.85–0.90  (44,203 rows have their top neighbour here)

**0.857** · coding/kodcode ↔ coding/kodcode

> Write a function that takes a list of integers and returns the product of all integers except for the highest and lowest value in the list. If the list has less than 3 integers, the function should return 0. For example: ```python product_except_extremes([1, 2, 3, 4, 5]) == 24 # exclude 1 and 5, product of [2 * 3 * 4] product_except_extremes([7, 10 …
>
> Implement a function that calculates the product of all elements except the current element for a given list of integers. Your function will receive a single argument: a list of integers. ## Assumptions: * The list will contain at least two elements. * All elements in the list are integers. * There can be negative integers and zeroes in the list. # …

**0.896** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to analyze a list of movie titles and identify the most common word used across all titles. The function should be case-insensitive and ignore common words like "the", "a", "an", "of", "in", "on", "and". The input will be a list of strings, each representing a movie title. The output should be a string representing the most  …
>
> Write a python function to analyze a list of painting titles and return the most common word used across all titles. The function should take a list of strings as input, where each string represents the title of a painting, and return a string representing the most frequently occurring word. Assume that the titles are case insensitive and words are …

**0.870** · coding/kodcode ↔ coding/kodcode

> def longest_ones_after_conversion(N: int, S: str) -> int: """ Returns the length of the longest contiguous segment of '1's that can be achieved by converting a contiguous segment of '0's to '1's. >>> longest_ones_after_conversion(3, "101") 3 >>> longest_ones_after_conversion(5, "11010") 4 >>> longest_ones_after_conversion(6, "000000") 1 """ def exe …
>
> from typing import List def longest_sequence_of_1s(bits: str) -> int: """ Returns the length of the longest sequence of 1s that can be created by flipping exactly one bit from 0 to 1. >>> longest_sequence_of_1s("11011101111") 8 >>> longest_sequence_of_1s("1111") 5 >>> longest_sequence_of_1s("1000001") 2 """ def test_example_1(): assert longest_sequ …

**0.850** · coding/kodcode ↔ coding/kodcode

> from typing import List def efficient_age_sort(ages: List[int]) -> List[int]: """ Sorts a list of ages using the Counting Sort algorithm. Ages range from -5 to 120 inclusive. >>> efficient_age_sort([23, -2, 35, 0, -3, 120, 5]) == [-3, -2, 0, 5, 23, 35, 120] >>> efficient_age_sort([]) == [] >>> efficient_age_sort([55, 55, 55]) == [55, 55, 55] >>> ef …
>
> def pigeonhole_sort_ages(ages): """ Sorts a list of user ages using Pigeonhole Sort. Parameters: ages (list of integers): The ages to be sorted (18 ≤ age ≤ 100). Returns: list of integers: Sorted list of ages. >>> pigeonhole_sort_ages([23, 32, 45, 19, 23, 45, 100, 18, 19]) [18, 19, 19, 23, 23, 32, 45, 45, 100] >>> pigeonhole_sort_ages([]) [] >>> pi …

**0.867** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to analyze a family tree and determine the number of unique generations within it. The input will be a list of tuples, where each tuple represents a parent-child relationship. Each relationship is given in the form (parent, child). Both parent and child are represented by strings which are unique identifiers for each individ …
>
> Write a python function to analyze a family tree and determine the number of generations it spans. Each person in the family tree is represented as a dictionary with the keys `name`, `children`, and `generation`. The `children` key holds a list of dictionaries for the person's direct descendants, and the `generation` key indicates which generation  …

**0.890** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to calculate the average number of letters per word in a given string. When I was a child, living through the war, we used to tell stories to pass the time. Each story, though not written, had a rhythm and a flow, much like a well-constructed sentence. I'd like a function that captures this essence by returning the average l …
>
> Write a python function to calculate the average word length of a given string. The function should take a single input, which is a string containing multiple words separated by spaces. It should return a float representing the average length of the words in the string. The average should be calculated by dividing the total number of characters in  …

**0.863** · coding/kodcode ↔ coding/kodcode

> You are given a list of integers and a series of operations that should be performed on this list. The operations can be of three types: 1. Add an integer to the list. 2. Remove an integer from the list (if it exists). 3. Compute and return the number of distinct integers currently in the list. Write a function `process_operations(operations: List[ …
>
> def process_operations(operations): """ Process a series of operations on a list and maintain the number of distinct elements. :param operations: List of operations where each operation is a tuple. The first element of the tuple is an integer representing the type of operation: - 1 x: Insert the integer x into the list. - 2 x: Remove one occurrence …

**0.863** · coding/kodcode ↔ coding/kodcode

> You are given a matrix of integers `mat` where each row is 0-indexed. The entire matrix is rotated to the right, one element at a time, such that the last element of each row becomes the first element of that row. This rotation is carried out `k` times. Write a function to compute the resulting matrix after `k` rotations. For instance, given the ma …
>
> def rotate_matrix(mat: List[List[int]], k: int) -> List[List[int]]: """ Rotate the matrix 90 degrees clockwise k times. Args: mat (List[List[int]]): A list of lists of integers representing the matrix k (int): Number of times the matrix should be rotated 90 degrees clockwise Returns: List[List[int]]: The matrix after performing the rotations Exampl …

**0.899** · coding/kodcode ↔ coding/kodcode

> You are monitoring a temperature sensor that sends a reading every minute. The sensor readings are integers that represent temperature in degrees Celsius. You want to find out the maximum range of temperatures recorded over any k consecutive minutes. Your task is to implement a function that, given a list of temperatures and an integer k, returns a …
>
> Given a sequence of non-negative integers, you need to find a subsequence such that the difference between the maximum and minimum elements is minimized, and the length of the subsequence is exactly k. Input: The first line of input contains an integer n (1 ≤ n ≤ 2·10^5) — the number of integers in the sequence. The second line contains n space-sep …

**0.886** · coding/kodcode ↔ coding/kodcode

> def count_valid_strokes(heights: List[int], k: int) -> int: """ Returns the count of valid strokes the painter can make in the skyline. heights: List[int] - the heights of the buildings. k: int - the number of consecutive buildings in one stroke. return: int - the number of valid strokes. >>> count_valid_strokes([1, 2, 3, 4, 5], 3) 3 >>> count_vali …
>
> def min_paint_strokes(n: int, k: int, heights: List[int]) -> int: """ Calculate the minimum number of strokes required to paint all fences. :param n: Integer, number of fences :param k: Integer, maximum number of heights can be painted in one stroke :param heights: List of integers, heights of the fences :return: Integer, minimum number of strokes  …

**0.854** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to calculate the total energy output of a solar panel array over a given period. Assume that each solar panel in the array has a constant energy output rate per hour. The function should take the following inputs: - `num_panels`: An integer representing the number of solar panels in the array. - `output_rate`: A float repres …
>
> Write a python function to calculate the total energy production of a solar panel array over a given period, considering daily variations in sunlight hours. The function should take the following inputs: 1. `panel_capacity`: A float representing the capacity of a single solar panel in kilowatts (kW). 2. `num_panels`: An integer representing the num …

**0.896** · coding/kodcode ↔ coding/kodcode

> def sort_by_length(arr): """ Returns a new array of the strings sorted by their lengths in ascending order. If two strings have the same length, their relative order should be the same as in the original array. Parameters: arr (list): An array of strings. Returns: list: A new array of strings sorted by their lengths. Examples: >>> sort_by_length([" …
>
> def sortByLength(arr): """ Write a function called `sortByLength` that takes an array of strings as input and returns a new array with the strings sorted in ascending order by their length. If two strings have the same length, they should appear in the order they appeared in the original array. Perform the sorting without using any built-in sort fu …

## cosine 0.90–0.93  (31,033 rows have their top neighbour here)

**0.909** · coding/kodcode ↔ coding/kodcode

> You are required to implement a function in Python that determines the minimum number of operations needed to convert one string into another using dynamic programming. The allowed operations are insert a character, delete a character, or replace a character. Implement the function `min_edit_distance(s1, s2)` as described below: ### Parameters - `s …
>
> **Question:** Write a function `min_edit_distance(str1, str2)` that computes the minimum edit distance between two strings `str1` and `str2` using dynamic programming. The allowed operations are insertion, deletion, or substitution of a single character. ### Function Signature ```python def min_edit_distance(str1: str, str2: str) -> int: pass ``` # …

**0.901** · coding/kodcode ↔ coding/kodcode

> def triangle(n): """ Given an odd integer n (>= 3), return a string that represents an isosceles triangle pattern. Args: n (int): An odd integer greater than or equal to 3. Returns: str: A string containing the isosceles triangle pattern. >>> triangle(3) ' # \n###\n # ' >>> triangle(5) ' # \n ### \n#####\n ### \n # ' """
>
> def print_isosceles_triangle(n: int) -> None: """ Prints an isosceles triangle of stars of height n. The nth row of the triangle contains 2n-1 stars, centered in the output. >>> print_isosceles_triangle(3) * *** ***** >>> print_isosceles_triangle(5) * *** ***** ******* ********* """

**0.920** · coding/magicoder ↔ coding/magicoder

> You are tasked with creating a URL routing system for a web application using Django. The provided code snippet is a part of the URL configuration for the application. Each URL pattern is associated with a specific view function. The URL patterns include paths for displaying ice cream lists, ice cream details, user profiles, and favorite ice cream  …
>
> You are tasked with implementing a URL routing system for a web application using Python's Django framework. The given code snippet represents a part of the URL configuration for a user profile module. Each URL pattern is associated with a specific view function that handles the corresponding HTTP request. Your task is to create a function that, gi …

**0.917** · coding/kodcode ↔ coding/kodcode

> import heapq class PriorityQueueNode: def __init__(self, data, priority): self.data = data self.priority = priority def __repr__(self): return "{}: {}".format(self.data, self.priority) class PriorityQueue: def __init__(self, items=None, priorities=None): """Create a priority queue with items (list or iterable). If items is not passed, create empty  …
>
> import heapq import itertools class PriorityQueueNode: def __init__(self, data, priority): self.data = data self.priority = priority def __repr__(self): return "{}: {}".format(self.data, self.priority) def __lt__(self, other): return self.priority > other.priority # max-heap class PriorityQueue: def __init__(self, items=None, priorities=None): self …

**0.929** · coding/kodcode ↔ coding/kodcode

> import random def is_prime(n, k=40): """ Return True if n is a probable prime using the Miller-Rabin test. """ ... def generate_prime_candidate(length): """ Generate an odd integer randomly """ ... def generate_prime_number(length): """ Return a prime number candidate of the specified length """ ... def gcd(a, b): ... def modinv(a, m): """ Return t …
>
> import random from typing import Optional, Tuple def is_probably_prime(num: int, k: int) -> bool: """ Uses the Miller-Rabin primality test to check if a number is a probable prime. Parameters: num (int): The number to test for primality. k (int): The number of iterations for the Miller-Rabin test (higher k increases the accuracy). Returns: bool: Tr …

**0.926** · coding/kodcode ↔ coding/kodcode

> ### Problem Statement: You are tasked with designing an algorithm that determines whether a given Sudoku puzzle is valid. The puzzle will be provided as a 9x9 grid, where some entries may be empty (represented by '.'), and the rest of the entries will be numbers from 1 to 9. A valid Sudoku puzzle must satisfy the following conditions: 1. Each row m …
>
> ## Sudoku Validator A Sudoku board is a 9x9 grid, where each cell contains a digit from 1 to 9 or is empty. To solve the Sudoku puzzle, the board's cells must be filled so that each row, each column, and each 3x3 subgrid contains all digits from 1 to 9 exactly once. ## Task Given a 9x9 grid of characters representing a Sudoku board, implement a fun …

**0.926** · coding/kodcode ↔ coding/kodcode

> You are given a sequence of length n composed of integers a1, a2, ..., an. You can perform the following operation exactly once: choose an integer x (1 ≤ x ≤ n) and either increase or decrease exactly x elements of the sequence by 1. Formally, for some chosen integer x, you can select exactly x distinct integers from the sequence and change each of …
>
> Polycarp has an array of integers $$$a_1, a_2, ..., a_n$$$, and he wants to perform exactly one operation on the array. In one operation, he can select any two distinct elements of the array, swap them, and then choose any element to increment or decrement by $$$1$$$ (including the elements swapped). He wants to know the minimum possible value of t …

**0.920** · coding/kodcode ↔ coding/kodcode

> def possible_to_color_graph(n: int, m: int, edges: List[Tuple[int, int]]) -> str: """ Given an undirected graph with `n` nodes and `m` edges, determine if it is possible to color the graph using exactly 3 colors such that no two adjacent nodes share the same color. If possible, output a valid coloring. Otherwise, output -1. >>> possible_to_color_gr …
>
> def is_3_colorable(n: int, m: int, edges: List[Tuple[int, int]]) -> str: """ Determine if it is possible to color the graph using exactly 3 colors such that no two adjacent nodes have the same color. >>> is_3_colorable(4, 4, [(1, 2), (2, 3), (3, 4), (4, 1)]) "YES" >>> is_3_colorable(3, 3, [(1, 2), (2, 3), (3, 1)]) "NO" >>> is_3_colorable(5, 0, [])  …

**0.903** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to calculate the total carbon footprint of an oil extraction operation given a list of activities and their corresponding carbon emissions. Each activity is represented as a dictionary with two keys: "name" (a string) and "emission" (a float representing the carbon emission in metric tons). The function should take a list of …
>
> Write a python function to calculate the total carbon footprint from a list of defense activities based on their individual emissions. Each activity is represented as a dictionary with two keys: `'activity'` (a string describing the activity) and `'emissions'` (a float representing the CO2 emissions in metric tons). The function should take a list  …

**0.914** · coding/magicoder ↔ coding/magicoder

> You are tasked with implementing a URL routing system for a web application using Django. The given code snippet represents a part of the URL configuration for the application. Each `path` function maps a URL pattern to a corresponding view function. Your task is to create a function that takes a URL path and returns the corresponding view function …
>
> You are working on a web application that uses the Django framework for its backend. The application has a URL configuration file where different URL patterns are mapped to corresponding views. The code snippet provided is a part of the URL configuration file. Your task is to create a function that takes a URL pattern and returns the view function  …

**0.920** · coding/kodcode ↔ coding/kodcode

> ### Find Missing Element in Array You are tasked with implementing a function that finds the missing element from an array of unique integers ranging from 1 to `n`, where only one number is missing. #### Function Signature ```python def find_missing_element(arr: List[int]) -> int: pass ``` #### Input and Output * **Input** * `arr` (List[int]): A li …
>
> ### Find Missing Element in the Array #### Objective You are tasked with writing a function to find the missing number in a given sequence of unique integers, ranging from 1 to n. ### Description Write a function `find_missing_number` that identifies the missing number from a given list of integers, where the list represents a sequence from 1 to n  …

**0.918** · coding/magicoder ↔ coding/magicoder

> You are tasked with creating a program to reverse the order of words in a given string. Your program should take a string as input and return the string with the order of words reversed. A word is defined as a sequence of non-space characters. For example: Input: "Hello world" Output: "world Hello" Input: "The quick brown fox" Output: "fox brown qu …
>
> You are tasked with creating a program to reverse the order of words in a given string. Your program should take a string as input and return the string with the order of words reversed. A word is defined as a sequence of non-space characters. For example, given the input string "hello world", the program should return "world hello". Write a functi …

## cosine 0.93–0.95  (22,384 rows have their top neighbour here)

**0.945** · coding/kodcode ↔ coding/kodcode

> Given a string `s` that contains only lowercase alphabets, you are allowed to perform at most `k` operations on it. In one operation, you can select any character in the string and change it to any other lowercase alphabet. Your goal is to maximize the number of consecutive identical characters in the resulting string. Return _the length of the lon …
>
> You are given a string `s` consisting of lowercase English letters and an integer `k`. Your goal is to perform `k` transformations on the string, where in each transformation, you can: - Select a character in the string and replace it with any other lowercase English letter. After performing exactly `k` transformations, return _the length of the lo …

**0.930** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to determine the number of unique words in a given sentence. The input will be a string containing a sentence, and the output should be an integer representing the count of unique words. Words are defined as sequences of characters separated by spaces, and the function should be case-insensitive, meaning "Word" and "word" sh …
>
> Write a python function to calculate the number of unique words in a given sentence. The function should take a single string as input, where the string represents a sentence. The output should be an integer representing the count of unique words, ignoring case sensitivity. Input: A single string `sentence` which may contain alphabetic characters a …

**0.937** · coding/kodcode ↔ coding/kodcode

> --- You are given an array of $n$ integers $a_1, a_2, \dots, a_n$. Your task is to find two indices $i$ and $j$ $(1 \le i < j \le n)$ such that the absolute difference between $a_i$ and $a_j$ is minimized. Write a function that returns the minimum absolute difference of $a_i$ and $a_j$ for given $i$ and $j$. -----Input----- The first line contains  …
>
> Given an array of integers, calculate the minimum absolute difference between any two elements in the array. The absolute difference is the positive difference between two values $a$ and $b$, expressed as $|a - b|$. Function Description Complete the minimumAbsoluteDifference function in the editor below. minimumAbsoluteDifference has the following  …

**0.941** · coding/kodcode ↔ coding/kodcode

> ### Matrix Rotation without Extra Space ### Problem Statement You are given an `n x n` 2D matrix representing an image, where each cell in the matrix contains an integer representing a pixel's value. Write a function to rotate the image by 90 degrees (clockwise) without using any extra space for another matrix. The rotation should be performed in-p …
>
> ### Matrix Rotation Challenge #### Problem Statement You are given an `n x n` 2D matrix representing an image. Rotate the image by 90 degrees (clockwise). You need to do this in-place, which means you have to modify the input matrix directly. #### Function Signature ```python def rotate_matrix(matrix: list[list[int]]) -> None: ``` #### Input - `mat …

**0.931** · coding/kodcode ↔ coding/kodcode

> from typing import List def longest_common_contiguous_substring(strings: List[str]) -> str: """ Finds the longest common contiguous substring that appears in every string in the list. If there are multiple substrings with the same maximum length, returns the one that appears first lexicographically. Args: strings (List[str]): A list of strings to b …
>
> def longest_common_substring(strings: List[str]) -> str: """ Identify the longest contiguous common substring among a list of strings. Args: strings (List[str]): A collection of strings of lowercase alphabets. Returns: str: The longest contiguous common substring. If there are multiple, returns the lexicographically smallest one. Examples: >>> long …

**0.932** · coding/kodcode ↔ coding/kodcode

> import torch class CustomFunction(torch.autograd.Function): @staticmethod def forward(ctx, input): """Compute the forward pass of the custom function f(x) = x^3 * sin(x) and save necessary tensors for the backward pass. Args: ctx: The context object that can be used to stash information for backward computation. input: The input tensor for which th …
>
> import torch from torch.autograd import Function class CustomFunction(Function): @staticmethod def forward(ctx, input): """ Compute the forward pass for the function f(x) = x^3 + sin(x). Save the input tensor for use in the backward pass. Args: ctx: Context object to save information for backward computation. input: Input tensor with requires_grad= …

**0.946** · coding/kodcode ↔ coding/kodcode

> You are given a sequence of integers where each integer appears exactly twice, except for one integer which appears only once. Design a function that identifies the integer that appears only once. Your algorithm should have a linear runtime complexity and use constant extra space. ### Example Input: [4, 1, 2, 1, 2] Output: 4 ### Constraints 1. Each …
>
> Consider a list of integers where every number appears exactly twice, except for one number which appears exactly once. Design an algorithm to find the number that appears only once. The algorithm should run in linear time and use constant space. Write a function `find_single_number` that takes a list of integers `nums` and returns the number that  …

**0.932** · coding/kodcode ↔ coding/kodcode

> import heapq class PriorityQueue: """ A priority queue implementation that supports both insertion of elements with specific priorities and extraction of the element with the highest priority. >>> pq = PriorityQueue() >>> pq.push('task1', 3) >>> pq.push('task2', 1) >>> pq.push('task3', 2) >>> pq.size() 3 >>> pq.pop() 'task1' >>> pq.pop() 'task3' >> …
>
> import heapq class HeapPriorityQueue: """ A priority queue implemented with a binary heap. The priority queue stores elements with their associated priority and supports insertion (`push`) and extraction of the highest priority element (`pop`). Example: >>> pq = HeapPriorityQueue() >>> pq.push('apple', 5) >>> pq.push('banana', 2) >>> pq.push('cherr …

**0.936** · coding/kodcode ↔ coding/kodcode

> from typing import List def max_energy(n: int, m: int, grid: List[List[int]]) -> int: """ Determine the maximum amount of energy the traveler can collect when moving optimally. >>> max_energy(3, 3, [ ... [1, 3, 1], ... [1, 5, 1], ... [4, 2, 1] ... ]) 12 >>> max_energy(1, 1, [[5]]) 5 >>> max_energy(1, 3, [[1, 2, 3]]) 6 >>> max_energy(3, 1, [[1], [2] …
>
> def max_energy_collected(N, M, grid): """Calculate the maximum energy that can be collected by the time astronauts reach the bottom-right cell of the grid. The function receives the dimensions of the grid, N (rows) and M (columns), and a 2D list `grid` representing the energy levels. >>> max_energy_collected(3, 3, [ [1, 3, 1], [1, 5, 1], [4, 2, 1]  …

**0.942** · coding/kodcode ↔ coding/kodcode

> def insertion_sort(arr: List[int]) -> List[int]: """ Sorts a list of integers in ascending order using the insertion sort algorithm. Parameters: arr (List[int]): A list of integers to be sorted where `1 <= len(arr) <= 10^4` and `-10^6 <= arr[i] <= 10^6`. Returns: List[int]: The list of integers sorted in ascending order. Example: >>> insertion_sort …
>
> from typing import List def insertion_sort(arr: List[int]) -> List[int]: """ Sorts the given list of integers in ascending order using the insertion sort algorithm. Parameters: arr (List[int]): A list of integers to be sorted. Returns: List[int]: The same list of integers sorted in ascending order. Examples: >>> insertion_sort([8, 4, 3, 7, 6, 1, 2, …

**0.946** · coding/kodcode ↔ coding/kodcode

> def find_pairs_with_sum(arr, target): """ Returns all unique pairs of indices where the numbers at those indices add up to the target sum. Parameters: arr (list of int): List of integers target (int): Target sum Returns: list of tuples: List of unique pairs of indices or "No pairs found" if no such pairs exist. Examples: >>> find_pairs_with_sum([2, …
>
> def find_pairs(arr, target): """ Given a list of integers `arr` and a target integer `target`, returns a list of tuples representing the unique pairs that sum up to the target. Example: >>> find_pairs([1, 2, 3, 4], 5) [(1, 4), (2, 3)] >>> find_pairs([0, -1, 2, -3, 1], 1) [(-1, 2), (0, 1)] >>> find_pairs([1, 2, 3, 4, 1, 3], 4) [(1, 3)] >>> find_pair …

**0.938** · coding/kodcode ↔ coding/kodcode

> ## Coding Assessment Question: #### Context: Circular primes are prime numbers that remain prime under all rotations of their digits. For instance, the digits of the number 197 can be rotated to form 971, and 719, all of which are prime numbers. Your task is to identify such circular primes up to a given limit. #### Problem Statement: Write a Pytho …
>
> ### Question: Detecting Circular Primes A **circular prime** is a prime number that remains prime under all rotations of its digits. For example, 197 is a circular prime because all rotations of its digits (197, 971, and 719) are themselves prime numbers. #### Task Write a function `find_circular_primes(limit)` that identifies all circular primes u …

## cosine 0.95–0.97  (22,077 rows have their top neighbour here)

**0.970** · coding/kodcode ↔ coding/kodcode

> from typing import List, Dict def find_scc(graph: Dict[int, List[int]]) -> List[List[int]]: """ Finds all strongly connected components (SCCs) in the given directed graph using Tarjan's algorithm. Parameters: graph (Dict[int, List[int]]): A dictionary representation of a directed graph where keys are node identifiers and values are lists of adjacen …
>
> def find_sccs(graph: dict[int, list[int]]) -> list[list[int]]: """ Finds all strongly connected components (SCCs) in a given directed graph using Tarjan's algorithm. :param graph: Directed graph represented as an adjacency list (dictionary). :return: A list of lists where each inner list is a SCC. >>> find_sccs({ 0: [1], 1: [2, 3], 2: [0], 3: [4],  …

**0.966** · coding/kodcode ↔ coding/kodcode

> def insert_sorted(array, value): """ Inserts the value into the sorted array in the appropriate position. Args: array (list): A list of integers sorted in ascending order. value (int): The integer value to be inserted. Returns: list: The sorted list after inserting the value. Example: >>> insert_sorted([1, 3, 5, 6], 5) [1, 3, 5, 5, 6] >>> insert_so …
>
> from typing import List def insert_value(sorted_array: List[int], value: int) -> List[int]: """ Insert value into its proper position in a sorted array. Parameters: sorted_array (List[int]): A list of sorted integers. value (int): The integer to insert into the sorted list. Returns: List[int]: A new list with the value inserted while maintaining th …

**0.956** · coding/kodcode ↔ coding/kodcode

> def solve(T: int, test_cases: List[Tuple[int, int, List[List[int]]]]) -> List[int]: """ Determine the maximum sum of a contiguous sub-grid within the grid for multiple test cases. Args: T (int): Number of test cases. test_cases (List[Tuple[int, int, List[List[int]]]]): List of test cases where each test case is a tuple containing: - an integer n re …
>
> def max_sum_subgrid(t: int, test_cases: List[Tuple[int, int, List[List[int]]]]) -> List[int]: """ This function takes the number of test cases and the test cases themselves, then returns the maximum sum of non-overlapping subgrids for each test case. Parameters: t (int): Number of test cases test_cases (list of tuples): Each tuple contains (n, m, g …

**0.966** · coding/kodcode ↔ coding/kodcode

> def merge_sorted_arrays(arr1: list[int], arr2: list[int]) -> list[int]: """ Merge two sorted lists into a new sorted list in non-decreasing order. >>> merge_sorted_arrays([1, 3, 5, 7], [2, 4, 6, 8]) == [1, 2, 3, 4, 5, 6, 7, 8] >>> merge_sorted_arrays([1, 4, 7], [2, 3, 5, 6]) == [1, 2, 3, 4, 5, 6, 7] >>> merge_sorted_arrays([1, 3, 5], [1, 2, 5, 6])  …
>
> def merge_sorted_arrays(list1: list[int], list2: list[int]) -> list[int]: """ Merge two sorted lists into one sorted list. >>> merge_sorted_arrays([1, 3, 5], [2, 4, 6]) [1, 2, 3, 4, 5, 6] >>> merge_sorted_arrays([1, 2, 3], []) [1, 2, 3] >>> merge_sorted_arrays([], [4, 5, 6]) [4, 5, 6] >>> merge_sorted_arrays([1, 2, 2], [2, 2, 3]) [1, 2, 2, 2, 2, 3] …

**0.953** · coding/kodcode ↔ coding/kodcode

> import copy class Node: def __init__(self, value): self.value = value self.children = [] def add_child(self, child_node): self.children.append(child_node) def __copy__(self): """Create a shallow copy of the Node instance.""" pass def __deepcopy__(self, memo): """Create a deep copy of the Node instance using a memo dictionary.""" pass def test_shall …
>
> import copy from typing import List class Node: def __init__(self, value): self.value = value self.children = [] def add_child(self, child_node): self.children.append(child_node) def __copy__(self): """ Create a shallow copy of the node. >>> original_node = Node(1) >>> child_node = Node(2) >>> original_node.add_child(child_node) >>> shallow_copy =  …

**0.957** · coding/kodcode ↔ coding/kodcode

> from typing import List def summarize_ranges(array: List[int]) -> List[str]: """Generate a summary of contiguous ranges from a sorted list of unique integers. Args: array (List[int]): A sorted list of unique integers representing activity times. Returns: List[str]: A list of strings, each representing a range of contiguous numbers from the input li …
>
> from typing import List def summarize_ranges(array: List[int]) -> List[str]: """ Summarize the continuous ranges found within a sorted list of unique integers. >>> summarize_ranges([0, 1, 2, 4, 5, 7]) ["0-2", "4-5", "7"] >>> summarize_ranges([1, 3, 5, 7]) ["1", "3", "5", "7"] >>> summarize_ranges([]) [] >>> summarize_ranges([1]) ["1"] """ # Your im …

**0.964** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to calculate the weighted mean of a list of numbers. The function should take two lists as input: `values` and `weights`. Both lists will have the same length, where `values[i]` is the value of the i-th observation and `weights[i]` is the corresponding weight. The function should return the weighted mean as a float. Inputs:  …
>
> Write a python function to calculate the weighted mean of a given list of numbers based on their corresponding weights. The inputs to the function should be two lists: `values` and `weights`, where `values` contains the data points and `weights` contains the respective weights for each data point. The function should return a single float represent …

**0.954** · coding/kodcode ↔ coding/kodcode

> def valid_palindrome_after_removal(s: str) -> str: """ Returns 'YES' if the string can be a palindrome after removing exactly one character; otherwise, 'NO'. >>> valid_palindrome_after_removal("abca") 'YES' >>> valid_palindrome_after_removal("racecar") 'YES' >>> valid_palindrome_after_removal("abc") 'NO' >>> valid_palindrome_after_removal("deeee")  …
>
> def can_be_palindrome_by_removal(S: str) -> str: """Determines if the string S can be made a palindrome by removing at most one character. Parameters: S (str): The input string. Returns: str: "YES" if it is possible, "NO" otherwise. >>> can_be_palindrome_by_removal("abcca") "YES" >>> can_be_palindrome_by_removal("abcdef") "NO" >>> can_be_palindrome …

**0.962** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to convert a list of strings into a single string where each word is separated by a hyphen ("-"). The function should take a list of strings as input and return a single string as output. For example, if the input list is `["machine", "learning", "is", "fun"]`, the expected output should be `"machine-learning-is-fun"`. Addit …
>
> Write a python function to convert a list of strings into a single string where each word is separated by a hyphen ("-"). The function should take a list of strings as input and return a single string as output. For example: - Input: `["bootcamp", "attendee", "transition"]` - Expected Output: `"bootcamp-attendee-transition"` Please ensure that the  …

**0.969** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to determine if a given string can be rearranged into a palindrome. A palindrome is a word, phrase, or sequence that reads the same backward as forward, ignoring spaces, punctuation, and capitalization. Your function should take a single argument, a string `s`, and return a boolean value: `True` if the string can be rearrang …
>
> Write a Python function to determine if a given string can be rearranged to form a palindrome. A palindrome is a word or phrase that reads the same backward as forward, ignoring spaces, punctuation, and capitalization. The function should ignore spaces and be case-insensitive. Input: A single string that may contain letters and spaces. The string c …

**0.964** · coding/kodcode ↔ coding/kodcode

> Ash Ketchum is on a quest to find rare Pokemon in a rectangular grid. The grid is represented as an "n x m" matrix where each cell contains a number representing the rarity level of a Pokemon in that cell. Ash wants to know the maximum rarity sum of Pokemon he can collect by starting from the top-left cell of the grid and moving only to the right o …
>
> Alice is participating in a programming competition where she needs to solve a grid-related problem. She has a grid of size n x m containing non-negative integers. Each cell (i, j) of the grid has a value grid[i][j]. Alice needs to find the maximum sum she can obtain by starting from the top-left cell (0, 0) and moving to the bottom-right cell (n-1 …

**0.950** · coding/magicoder ↔ coding/magicoder

> You are given a list of integers and a target value. Your task is to implement a function `find_target_indices(nums: List[int], target: int) -> List[Tuple[int, int]]` that returns a list of tuples, where each tuple contains the indices of two elements from the input list that sum up to the target value. If no such pair exists, return an empty list. …
>
> You are given a list of integers and a target value. Your task is to implement a function `find_target_indices(nums, target)` that returns the indices of two numbers from the list that add up to the target value. If no such pair exists, the function should return an empty list. For example, given the list `nums = [2, 7, 11, 15]` and the target `tar …

## cosine 0.97–1.00  (23,064 rows have their top neighbour here)

**0.983** · coding/kodcode ↔ coding/kodcode

> def count_divisibles(a: int, b: int, k: int) -> int: """ Returns the total number of integers divisible by k in the range between a and b inclusive. >>> count_divisibles(1, 10, 2) 5 >>> count_divisibles(20, 30, 3) 4 >>> count_divisibles(5, 15, 5) 3 >>> count_divisibles(100, 200, 25) 5 """
>
> def count_divisibles(a: int, b: int, k: int) -> int: """ Returns the count of numbers between a and b (inclusive) that are divisible by k. >>> count_divisibles(1, 10, 2) 5 >>> count_divisibles(3, 15, 3) 5 >>> count_divisibles(2, 6, 10) 0 >>> count_divisibles(12, 12, 3) 1 >>> count_divisibles(1, 1000000000, 1000000000) 1 >>> count_divisibles(1, 10** …

**0.971** · coding/kodcode ↔ coding/kodcode

> def find_single_number(a: List[int]) -> int: """ Returns the integer that appears only once in the list. >>> find_single_number([4, 1, 2, 1, 2]) 4 >>> find_single_number([2, 2, 3, 4, 3]) 4 >>> find_single_number([10000, 99999, 10000, 500, 500]) 99999 >>> find_single_number([7]) 7 >>> find_single_number([i for i in range(1, 1000)] + [5000] + [i for  …
>
> def find_single_number(nums): """ Returns the single integer that appears only once in the list. >>> find_single_number([4, 1, 2, 1, 2]) 4 >>> find_single_number([2, 2, 3, 2, 2]) 3 """

**0.977** · coding/kodcode ↔ coding/kodcode

> from typing import List, Tuple def max_overlapping_events(events: List[Tuple[int, int]]) -> int: """ Given a list of events with their start and end times, return the maximum number of events overlapping at any given time. >>> max_overlapping_events([(1, 5), (2, 6), (4, 7), (5, 8)]) == 3 >>> max_overlapping_events([(1, 2), (3, 4), (5, 6), (7, 8)])  …
>
> def maxOverlappingEvents(events: List[List[int]]) -> int: """ Returns the maximum number of overlapping events at any time. >>> maxOverlappingEvents([[1, 4], [2, 5], [7, 9], [5, 8]]) == 2 >>> maxOverlappingEvents([[1, 2], [3, 4]]) == 1 >>> maxOverlappingEvents([[1, 4], [2, 5]]) == 2 >>> maxOverlappingEvents([[1, 4], [2, 5], [3, 6]]) == 3 >>> maxOve …

**0.981** · coding/kodcode ↔ coding/kodcode

> def rob(nums): """ Determine the maximum amount of money you can rob tonight without alerting the police, where adjacent houses have security systems connected. :param nums: List[int] :return: int Examples: >>> rob([2, 3, 2]) 3 >>> rob([1, 2, 3, 1]) 4 """
>
> def rob(nums: List[int]) -> int: """ Calculate the maximum amount of money you can rob tonight without alerting police. You cannot rob two adjacent houses. >>> rob([]) == 0 >>> rob([5]) == 5 >>> rob([2, 3]) == 3 >>> rob([1, 2, 3, 1]) == 4 >>> rob([2, 7, 9, 3, 1]) == 12 >>> rob([5, 5, 5, 5, 5]) == 15 >>> rob([100, 1, 1, 100]) == 200 >>> rob([10, 20, …

**0.971** · coding/kodcode ↔ coding/kodcode

> def max_points_on_a_line(points: List[List[int]]) -> int: """ Find the maximum number of points that lie on the same straight line passing through any two given points. >>> max_points_on_a_line([[1, 1], [2, 2], [3, 3]]) 3 >>> max_points_on_a_line([[1, 1], [3, 2], [5, 3], [4, 1], [2, 3], [1, 4]]) 4 """
>
> def max_points_on_line(points: List[Tuple[int, int]]) -> int: """ Given a list of points on a 2D plane, where each point is represented as a pair of integers (x, y), return the maximum number of points that lie on the same straight line. >>> max_points_on_line([[1,1],[2,2],[3,3]]) 3 >>> max_points_on_line([[0, 0], [0, 1], [0, 2], [0, 3]]) 4 >>> max …

**0.973** · coding/tulu_personas_code ↔ coding/tulu_personas_code

> Write a python function to calculate the Body Mass Index (BMI) and categorize the health status based on the BMI value. The function should take two inputs: weight in kilograms (a float) and height in meters (a float). It should return a string indicating the BMI category. The BMI is calculated using the formula: \[ \text{BMI} = \frac{\text{weight} …
>
> Write a python function to calculate the Body Mass Index (BMI) and categorize the health status based on the BMI value. The function should take two inputs: `weight` in kilograms (a float or integer) and `height` in meters (a float or integer). The function should return a string indicating the BMI category, which is determined as follows: - "Under …

**0.983** · coding/kodcode ↔ coding/kodcode

> def unique_paths_with_obstacles(obstacle_grid): """ Given a 2D grid where '1' represents obstacles and '0' represents free space, computes the number of unique paths from top-left to bottom-right avoiding obstacles. The top-left corner is obstacle_grid[0][0], and the bottom-right corner is obstacle_grid[m-1][n-1]. >>> unique_paths_with_obstacles([[ …
>
> def unique_paths_with_obstacles(grid): """ Returns the number of unique paths from the top-left corner to the bottom-right corner of a grid that contains obstacles. >>> unique_paths_with_obstacles([[0, 0, 0], [0, 1, 0], [0, 0, 0]]) 2 >>> unique_paths_with_obstacles([[1, 0, 0], [0, 0, 0], [0, 0, 0]]) 0 >>> unique_paths_with_obstacles([[0, 0, 0], [0, …

**0.973** · coding/kodcode ↔ coding/kodcode

> import codecs def register_codec(search_function: callable) -> int: """Registers a new codec search function.""" pass def unregister_codec(search_function: callable) -> int: """Unregisters an existing codec search function.""" pass def is_known_encoding(encoding: str) -> bool: """Returns True if the encoding is known; otherwise, False. >>> is_known …
>
> import codecs from typing import Callable, Dict def register_codec(search_function: Callable) -> bool: """ Register a new codec search function. >>> def search_function(encoding): ... return None >>> register_codec(search_function) True """ pass def unregister_codec(search_function: Callable) -> bool: """ Unregister an existing codec search functio …

**0.991** · coding/kodcode ↔ coding/kodcode

> def longest_consecutive_sequence(nums): """ Finds the length of the longest consecutive elements sequence in the list. >>> longest_consecutive_sequence([100, 4, 200, 1, 3, 2]) 4 >>> longest_consecutive_sequence([9, 1, 4, 7, 3, -1, 0, 5, 8, -1, 6]) 7 >>> longest_consecutive_sequence([]) 0 >>> longest_consecutive_sequence([1]) 1 >>> longest_consecuti …
>
> def longest_consecutive_sequence(nums: List[int]) -> int: """ Returns the length of the longest consecutive elements sequence in a list of integers. >>> longest_consecutive_sequence([100, 4, 200, 1, 3, 2]) 4 >>> longest_consecutive_sequence([]) 0 >>> longest_consecutive_sequence([0, -1, 1, 2, -2, 3, -3]) 7 """

**0.980** · coding/kodcode ↔ coding/kodcode

> def largest_island(grid: List[List[int]]) -> int: """ Returns the size of the largest island in grid after flipping at most one 0 to 1. Args: grid (List[List[int]]): A binary matrix where grid[i][j] is 0 (water) or 1 (land). Returns: int: The size of the largest possible island. >>> largest_island([ ... [1, 0], ... [0, 1] ... ]) 3 >>> largest_islan …
>
> def largest_island(grid: List[List[int]]) -> int: """ Given a 2D array grid representing an N x N grid filled with 0s and 1s, where 1 represents land and 0 represents water, find the largest island that can be formed by flipping exactly one 0 to 1. An island is considered to be formed by connected 1s horizontally or vertically. Assume there is at l …

**0.991** · coding/kodcode ↔ coding/kodcode

> def longestCommonPrefix(paths: List[str]) -> str: """ Returns the longest common prefix of the directory paths that is a valid path. >>> longestCommonPrefix(["/home/user/project", "/home/user/docs", "/home/user/project/src"]) '/home/user' >>> longestCommonPrefix(["/var/logs/syslog", "/var/tmp/cache", "/var/logs/"]) '/var' """
>
> def longest_common_prefix(paths: List[str]) -> str: """ Finds the longest common prefix among a list of directory paths. >>> longest_common_prefix(["/home/user/documents", "/home/user/downloads", "/home/user/photos"]) '/home/user/' >>> longest_common_prefix(["/var/log/apache2", "/var/log/mysql", "/var/lib/mysql"]) '/var/' >>> longest_common_prefix( …

**0.983** · coding/kodcode ↔ coding/kodcode

> def total_water_trapped(heights: List[int]) -> int: """ Calculates the total amount of water trapped on roofs of buildings after rainfall. :param heights: List[int] - List of building heights. :return: int - Total units of water trapped. >>> total_water_trapped([0, 1, 0, 2, 1, 0]) == 1 >>> total_water_trapped([1, 2, 3, 4, 5]) == 0 >>> total_water_t …
>
> def calculate_trapped_water(heights: List[int]) -> int: """ Calculates the total amount of water trapped between buildings. >>> calculate_trapped_water([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) 6 >>> calculate_trapped_water([4, 2, 0, 3, 2, 5]) 9 >>> calculate_trapped_water([1, 1, 1, 1]) 0 >>> calculate_trapped_water([1, 0, 1]) 1 >>> calculate_trapped_w …
