# OOD overlap examples (v2 P4)

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: You are required to implement a function `longest_common_subsequence` that finds the length of the longest subsequence present in both of the given two strings. A subsequence is a sequence that appears in the same relative order, but not necessarily contiguous. The function signature is as follows: ```python def longest_common_subsequence(str1, str2): """ Finds the length of the longest
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: You are tasked with writing a function `longest_palindromic_subsequence` that finds the longest palindromic subsequence in a given string. A palindromic subsequence is a sequence that can be derived from the original string by deleting some or no elements without changing the order of the remaining characters, and reads the same backward as forward. To achieve this, you may use dynamic programmin
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: def min_operations(source: str, target: str) -> int: """ Returns the minimum number of operations required to convert source string to target string. Allowed operations are insert a character, delete a character, and replace a character. """ m, n = len(source), len(target) dp = [[0] * (n + 1) for _ in range(m + 1)] # Initialize the table with base cases for i in ra
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: ### Implement a `spell_checker` function to identify misspelled words and suggest corrections using the provided dictionary. def spell_checker(filename: str, dictionary: list) -> dict: """ Spell checker function to identify misspelled words and suggest corrections. Args: - filename (str): The name of the text file containing the words to check. - dictionary (list): A list
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · HumanEval HumanEval/123#123 · score 1.000 · flag True · coding/kodcode

> pool: A famous programmer, Alexa, is fascinated by number sequences and their hidden patterns. One day, she came across an interesting sequence problem and she needs your help to solve it. The sequence is generated based on the following rules: 1. The sequence starts with a single integer 1. 2. For each subsequent term, if the previous term is even, the next term is the previous term divided by 2. 3. If
>
> bench: def get_odd_collatz(n): """ Given a positive integer n, return a sorted list that has the odd numbers in collatz sequence. The Collatz conjecture is a conjecture in mathematics that concerns a sequence defined as follows: start with any positive integer n. Then each term is obtained from the previous term as follows: if the previous term is even, the next term is one half of

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: ### Longest Common Subsequence As part of your exploration of dynamic programming and optimization problems, you have studied various classic challenges, including finding the Longest Common Subsequence (LCS). The LCS problem involves finding the longest subsequence present in both given sequences, which does not necessarily have to be contiguous. Write a Python function `longest_common_subseque
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · HumanEval HumanEval/78#78 · score 1.000 · flag True · coding/kodcode

> pool: def filter_primes(input_list): """ Filters and returns the list with only the prime numbers from the original list. A prime number is a natural number greater than 1 that is not a product of two smaller natural numbers. >>> filter_primes([4, 5, 6, 7, 8]) # returns [5, 7] >>> filter_primes([2, 3, 5, 7, 11]) # returns [2, 3, 5, 7, 11] >>> filter_primes([4, 6, 8, 10, 12])
>
> bench: def hex_key(num): """You have been tasked to write a function that receives a hexadecimal number as a string and counts the number of hexadecimal digits that are primes (prime number, or a prime, is a natural number greater than 1 that is not a product of two smaller natural numbers). Hexadecimal digits are 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, A, B, C, D, E, F. Prime numbers a

**ngram** · HumanEval HumanEval/78#78 · score 1.000 · flag True · coding/kodcode

> pool: Create a function named `filter_prime_numbers` that takes a list of integers as input and returns a new list containing only the prime numbers from the original list. ### Function Requirements: 1. **Function Name**: `filter_prime_numbers(numbers)` 2. **Inputs**: - A list of integers `numbers`. 3. **Outputs**: - A list of integers containing only the prime numbers from the input list. ### C
>
> bench: def hex_key(num): """You have been tasked to write a function that receives a hexadecimal number as a string and counts the number of hexadecimal digits that are primes (prime number, or a prime, is a natural number greater than 1 that is not a product of two smaller natural numbers). Hexadecimal digits are 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, A, B, C, D, E, F. Prime numbers a

**ngram** · HumanEval HumanEval/78#78 · score 1.000 · flag True · coding/kodcode

> pool: ### Coding Challenge: Generate Prime Numbers #### Background A prime number is a natural number greater than 1 that is not a product of two smaller natural numbers. In other words, it has no positive divisors other than 1 and itself. #### Task Write a function `generate_primes(n: int) -> List[int]` that generates all prime numbers less than or equal to a given integer `n`. #### Input - A single
>
> bench: def hex_key(num): """You have been tasked to write a function that receives a hexadecimal number as a string and counts the number of hexadecimal digits that are primes (prime number, or a prime, is a natural number greater than 1 that is not a product of two smaller natural numbers). Hexadecimal digits are 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, A, B, C, D, E, F. Prime numbers a

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: def precompute_sums(grid, M, N): """ Precomputes the prefix sums for the grid to allow quick sum calculation for any sub-grid. """ prefix_sums = [[0] * (N + 1) for _ in range(M + 1)] for i in range(1, M + 1): for j in range(1, N + 1): prefix_sums[i][j] = grid[i-1][j-1] + prefix_sums[i-1][j] + prefix_sums[i][j-1] - prefix_sums[i-1][j-1] return prefi
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: [Completion Task in Python] def lcs_length(X: str, Y: str) -> int: """ Returns the length of the Longest Common Subsequence (LCS) of X and Y. """ m = len(X) n = len(Y) # Create a 2D table to store lengths of LCS of substrings dp = [[0] * (n + 1) for _ in range(m + 1)] # Fill dp array from bottom up for i in range(m + 1): for j in range(n + 1):
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: ### Problem: Longest Common Subsequence Length #### Context One of the common problems in computer science involves finding similarities between sequences. The Longest Common Subsequence (LCS) problem is of particular interest in various fields such as bioinformatics, text comparison, and version control systems. The LCS of two sequences is the longest subsequence present in both of them. #### Q
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**ngram** · HumanEval HumanEval/82#82 · score 1.000 · flag True · coding/kodcode

> pool: Write a function that takes a string and returns `True` if the string contains every vowel at least once (a, e, i, o, u), and `False` otherwise. The function should not be case-sensitive. If the parameter is not a string or is an empty string, return `False`. For Example: `contains_all_vowels("Education")` should return `True` `contains_all_vowels("Programming")` should return `False` ### Forma
>
> bench: def prime_length(string): """Write a function that takes a string and returns True if the string length is a prime number or False otherwise Examples prime_length('Hello') == True prime_length('abcdcba') == True prime_length('kittens') == True prime_length('orange') == False """

**ngram** · HumanEval HumanEval/40#40 · score 1.000 · flag True · coding/kodcode

> pool: Create a function that takes a list of integers and an integer `k`, and returns `True` if there are three distinct elements in the list that sum up to `k`. The function should efficiently handle large lists and raise an exception if the list contains fewer than three elements. The function should return: bool: True if there exists a triplet in the list that sums up to `k`, False otherwise. Yo
>
> bench: def triples_sum_to_zero(l: list): """ triples_sum_to_zero takes a list of integers as an input. it returns True if there are three distinct elements in the list that sum to zero, and False otherwise. >>> triples_sum_to_zero([1, 3, 5, 0]) False >>> triples_sum_to_zero([1, 3, -2, 1]) True >>> triples_sum_to_zero([1, 2, 3, 7]) False >>> triples_sum_to_ze

**ngram** · question 124#43 · score 1.000 · flag True · coding/kodcode

> pool: def longest_common_subsequence(nums1, nums2): """ Determine the length of the longest common subsequence (LCS) of nums1 and nums2. >>> longest_common_subsequence([1, 3, 4, 1, 2, 1], [3, 2, 1, 4, 1, 2, 1]) 5 >>> longest_common_subsequence([1, 2, 3, 4], [1, 3, 4, 2]) 3 """ n, m = len(nums1), len(nums2) # Create a (n+1) x (m+1) DP table dp = [[0] * (m
>
> bench: Here is a Python function to find the length of the longest common subsequence of two input strings. Can you identify any bug in this function? ``` def longest_common_subsequence_length(str1, str2): m = len(str1) n = len(str2) dp = [[0] * (n + 1) for _ in range(m + 1)] for i in range(1, m + 1): for j in range(1, n + 1): if str1[i - 1] == str2[j - 1]:

**emb** · HumanEval HumanEval/58#58 · score 0.908 · flag True · coding/kodcode

> pool: def findCommonElements(nums1, nums2): """ Returns a list of unique common elements between nums1 and nums2. >>> findCommonElements([1, 2, 2, 1], [2, 2]) == [2] >>> findCommonElements([4, 9, 5], [9, 4, 9, 8, 4]) == sorted([4, 9]) >>> findCommonElements([1, 3, 5], [2, 4, 6]) == [] >>> findCommonElements([2, 2, 2], [2, 2, 2]) == [2] >>> findCommonElements([], []) == [] >>>
>
> bench: def common(l1: list, l2: list): """Return sorted unique common elements for two lists. >>> common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) [1, 5, 653] >>> common([5, 3, 2, 8], [3, 2]) [2, 3] """

**emb** · HumanEval HumanEval/58#58 · score 0.900 · flag True · coding/kodcode

> pool: def intersection(arr1, arr2): """ Returns a list containing the unique elements that are present in both input lists. >>> intersection([1, 2, 2, 1], [2, 2]) [2] >>> intersection([4, 9, 5], [9, 4, 9, 8, 4]) [4, 9] """
>
> bench: def common(l1: list, l2: list): """Return sorted unique common elements for two lists. >>> common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) [1, 5, 653] >>> common([5, 3, 2, 8], [3, 2]) [2, 3] """

**emb** · HumanEval HumanEval/39#39 · score 0.944 · flag True · coding/kodcode

> pool: def is_prime(num): """ Returns True if num is a prime number, False otherwise. """ if num <= 1: return False if num <= 3: return True if num % 2 == 0 or num % 3 == 0: return False i = 5 while i * i <= num: if num % i == 0 or num % (i + 2) == 0: return False i += 6 return True def nth_prime_fibonacci(n): """ Return
>
> bench: def prime_fib(n: int): """ prime_fib returns n-th number that is a Fibonacci number and it's also prime. >>> prime_fib(1) 2 >>> prime_fib(2) 3 >>> prime_fib(3) 5 >>> prime_fib(4) 13 >>> prime_fib(5) 89 """

**emb** · HumanEval HumanEval/40#40 · score 0.905 · flag True · coding/kodcode

> pool: def has_triplet_with_sum_zero(arr: List[int]) -> bool: """ Checks if there exists a triplet in the array such that the sum of the triplet is zero. Args: arr (list of int): List of integers to check. Returns: bool: True if such a triplet exists, False otherwise. >>> has_triplet_with_sum_zero([-1, 0, 1, 2, -1, -4]) True >>> has_triplet_with_sum_zer
>
> bench: def triples_sum_to_zero(l: list): """ triples_sum_to_zero takes a list of integers as an input. it returns True if there are three distinct elements in the list that sum to zero, and False otherwise. >>> triples_sum_to_zero([1, 3, 5, 0]) False >>> triples_sum_to_zero([1, 3, -2, 1]) True >>> triples_sum_to_zero([1, 2, 3, 7]) False >>> triples_sum_to_ze

**emb** · HumanEval HumanEval/55#55 · score 0.922 · flag True · coding/kodcode

> pool: def fibonacci(n: int) -> int: """ Returns the nth Fibonacci number. >>> fibonacci(0) 0 >>> fibonacci(1) 1 >>> fibonacci(5) 5 >>> fibonacci(10) 55 >>> fibonacci(20) 6765 >>> fibonacci(30) 832040 """
>
> bench: def fib(n: int): """Return n-th Fibonacci number. >>> fib(10) 55 >>> fib(1) 1 >>> fib(8) 21 """

**emb** · HumanEval HumanEval/13#13 · score 0.935 · flag True · coding/kodcode

> pool: import math def gcd(n: int, m: int) -> int: """ Returns the greatest common divisor of n and m. >>> gcd(12, 15) 3 >>> gcd(17, 31) 1 >>> gcd(100, 75) 25 """
>
> bench: def greatest_common_divisor(a: int, b: int) -> int: """ Return a greatest common divisor of two integers a and b >>> greatest_common_divisor(3, 5) 1 >>> greatest_common_divisor(25, 15) 5 """

**emb** · HumanEval HumanEval/47#47 · score 0.906 · flag True · coding/kodcode

> pool: def find_median(nums: List[int]) -> int: """ Returns the median value of a list of numbers. >>> find_median([1, 2, 3, 4, 5]) == 3 >>> find_median([11, 23, 3, 42, 15]) == 15 >>> find_median([7, 8, 9]) == 8 >>> find_median([-5, -1, -10, -3, -7]) == -5 >>> find_median([-10, 0, 10]) == 0 >>> find_median([42]) == 42 """
>
> bench: def median(l: list): """Return median of elements in the list l. >>> median([3, 1, 2, 4, 5]) 3 >>> median([-10, 4, 6, 1000, 10, 20]) 15.0 """

**emb** · HumanEval HumanEval/26#26 · score 0.919 · flag True · coding/kodcode

> pool: def remove_duplicates(int_list: list) -> list: """ Removes duplicates from the list while maintaining the order of the first occurrences. >>> remove_duplicates([1, 2, 3, 2, 4, 3, 5]) [1, 2, 3, 4, 5] >>> remove_duplicates([4, 5, 4, 4, 7, 8]) [4, 5, 7, 8] >>> remove_duplicates([]) [] >>> remove_duplicates([1, 1, 1, 1, 1]) [1] >>> remove_duplicates([5, 6,
>
> bench: from typing import List def remove_duplicates(numbers: List[int]) -> List[int]: """ From a list of integers, remove all elements that occur more than once. Keep order of elements left the same as in the input. >>> remove_duplicates([1, 2, 3, 2, 4]) [1, 3, 4] """

**emb** · HumanEval HumanEval/55#55 · score 0.920 · flag True · coding/kodcode

> pool: def fib(n: int) -> int: """ Calculate the nth Fibonacci number. The Fibonacci sequence is defined as follows: - Fib(1) = 1 - Fib(2) = 1 - Fib(n) = Fib(n-1) + Fib(n-2) for n > 2 >>> fib(1) 1 >>> fib(2) 1 >>> fib(3) 2 >>> fib(4) 3 >>> fib(5) 5 >>> fib(6) 8 >>> fib(7) 13 >>> fib(8) 21 >>> fib(9) 34
>
> bench: def fib(n: int): """Return n-th Fibonacci number. >>> fib(10) 55 >>> fib(1) 1 >>> fib(8) 21 """

**emb** · HumanEval HumanEval/58#58 · score 0.909 · flag True · coding/kodcode

> pool: def intersection(list1, list2): """ Returns the sorted list of unique elements that appear in both input lists. Args: list1 -- First list of integers list2 -- Second list of integers Returns: List of unique integers present in both lists, sorted in ascending order. """
>
> bench: def common(l1: list, l2: list): """Return sorted unique common elements for two lists. >>> common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) [1, 5, 653] >>> common([5, 3, 2, 8], [3, 2]) [2, 3] """

**emb** · HumanEval HumanEval/51#51 · score 0.931 · flag True · coding/kodcode

> pool: def remove_vowels(s: str) -> str: """ Write a function that takes a string as input and returns a new string with all vowels removed. >> remove_vowels("aeiouAEIOU") "" >> remove_vowels("Hello, World!") "Hll, Wrld!" """
>
> bench: def remove_vowels(text): """ remove_vowels is a function that takes string and returns string without vowels. >>> remove_vowels('') '' >>> remove_vowels("abcdef\nghijklm") 'bcdf\nghjklm' >>> remove_vowels('abcdef') 'bcdf' >>> remove_vowels('aaaaa') '' >>> remove_vowels('aaBAA') 'B' >>> remove_vowels('zbcd') 'zbcd' """

**emb** · HumanEval HumanEval/26#26 · score 0.912 · flag True · coding/kodcode

> pool: def remove_duplicates(numList: List[int]) -> List[int]: """ Returns a new list with duplicates removed, maintaining original order. >>> remove_duplicates([4, 5, 8, 4, 5, 2, 1, 8, 2]) [4, 5, 8, 2, 1] >>> remove_duplicates([1, 2, 3, 4, 5]) [1, 2, 3, 4, 5] >>> remove_duplicates([]) [] >>> remove_duplicates([1]) [1] >>> remove_duplicates([1, 1, 1, 1]) [1]
>
> bench: from typing import List def remove_duplicates(numbers: List[int]) -> List[int]: """ From a list of integers, remove all elements that occur more than once. Keep order of elements left the same as in the input. >>> remove_duplicates([1, 2, 3, 2, 4]) [1, 3, 4] """

**emb** · HumanEval HumanEval/59#59 · score 0.940 · flag True · coding/kodcode

> pool: def largest_prime_divisor(n: int) -> int: """ Returns the largest prime divisor of n. >>> largest_prime_divisor(100) 5 >>> largest_prime_divisor(97) 97 """
>
> bench: def largest_prime_factor(n: int): """Return the largest prime factor of n. Assume n > 1 and is not a prime. >>> largest_prime_factor(13195) 29 >>> largest_prime_factor(2048) 2 """

**emb** · HumanEval HumanEval/26#26 · score 0.910 · flag True · coding/kodcode

> pool: def remove_duplicates(lst: List[int]) -> List[int]: """ Removes duplicates from the input list while preserving the order of first occurrence of each element. >>> remove_duplicates([1, 2, 3, 4, 5]) == [1, 2, 3, 4, 5] >>> remove_duplicates([1, 2, 2, 3, 4, 4, 5]) == [1, 2, 3, 4, 5] >>> remove_duplicates([1, 1, 1, 1, 1]) == [1] >>> remove_duplicates([]) == [] >>> remov
>
> bench: from typing import List def remove_duplicates(numbers: List[int]) -> List[int]: """ From a list of integers, remove all elements that occur more than once. Keep order of elements left the same as in the input. >>> remove_duplicates([1, 2, 3, 2, 4]) [1, 3, 4] """

**emb** · HumanEval HumanEval/55#55 · score 0.911 · flag True · coding/kodcode

> pool: def fibonacci(n: int) -> int: """ Returns the nth Fibonacci number. >>> fibonacci(0) == 0 >>> fibonacci(1) == 1 >>> fibonacci(2) == 1 >>> fibonacci(3) == 2 >>> fibonacci(10) == 55 >>> fibonacci(20) == 6765 >>> fibonacci(30) == 832040 >>> fibonacci(50) == 12586269025 """
>
> bench: def fib(n: int): """Return n-th Fibonacci number. >>> fib(10) 55 >>> fib(1) 1 >>> fib(8) 21 """

**kodcode** · kodcode_label  · score 0.916 · flag True · coding/kodcode

> pool: def fibonacci(N: int) -> int: """ Create a function that takes a positive integer N (1 ≤ N ≤ 10), and returns the Nth Fibonacci number. The Fibonacci sequence is defined as follows: - F(1) = 0 - F(2) = 1 - F(n) = F(n-1) + F(n-2) for n > 2 Args: N : int : the position in the Fibonacci sequence (1 ≤ N ≤ 10) Returns: int : the Nth Fibonacci number.
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.917 · flag True · coding/kodcode

> pool: def fibonacci(n: int) -> int: """ Returns the nth term in the Fibonacci sequence. >>> fibonacci(1) # Output: 0 >>> fibonacci(2) # Output: 1 >>> fibonacci(10) # Output: 34 >>> fibonacci(50) # Output: 7778742049 """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.911 · flag True · coding/kodcode

> pool: def count_vowels(s: str) -> int: """Returns the number of vowels (a, e, i, o, u) in the given string s. >>> count_vowels('aeiou') 5 >>> count_vowels('bcdfg') 0 >>> count_vowels('hello world') 3 >>> count_vowels('') 0 >>> count_vowels('aaaa') 4 >>> count_vowels('eeee') 4 >>> count_vowels('iiii') 4 >>> count_vowels('oooo') 4 >>> count_vowels('uuuu') 4 >>>
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.942 · flag True · coding/kodcode

> pool: def fibonacci(n: int) -> int: """ Returns the nth Fibonacci number. >>> fibonacci(0) 0 >>> fibonacci(1) 1 >>> fibonacci(5) 5 >>> fibonacci(10) 55 >>> fibonacci(20) 6765 >>> fibonacci(30) 832040 """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.912 · flag True · coding/kodcode

> pool: def find_median(nums: List[int]) -> int: """ Returns the median value of a list of numbers. >>> find_median([1, 2, 3, 4, 5]) == 3 >>> find_median([11, 23, 3, 42, 15]) == 15 >>> find_median([7, 8, 9]) == 8 >>> find_median([-5, -1, -10, -3, -7]) == -5 >>> find_median([-10, 0, 10]) == 0 >>> find_median([42]) == 42 """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.908 · flag True · coding/kodcode

> pool: import math def is_prime(n: int) -> str: """ Determines if the given number n is a prime number. Returns "Prime" if n is a prime number and "Not prime" if n is not a prime number. >>> is_prime(29) 'Prime' >>> is_prime(100) 'Not prime' """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.946 · flag True · coding/kodcode

> pool: def fib(n: int) -> int: """ Calculate the nth Fibonacci number. The Fibonacci sequence is defined as follows: - Fib(1) = 1 - Fib(2) = 1 - Fib(n) = Fib(n-1) + Fib(n-2) for n > 2 >>> fib(1) 1 >>> fib(2) 1 >>> fib(3) 2 >>> fib(4) 3 >>> fib(5) 5 >>> fib(6) 8 >>> fib(7) 13 >>> fib(8) 21 >>> fib(9) 34
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.901 · flag True · coding/kodcode

> pool: def count_vowels(strings): """ Returns a list of number of vowels for each string in the input list. >>> count_vowels(["hello"]) [2] >>> count_vowels(["hello", "world", "programming"]) [2, 1, 3] >>> count_vowels(["aeiou"]) [5] >>> count_vowels(["a", "e", "i", "o", "u"]) [1, 1, 1, 1, 1] >>> count_vowels(["bcd", "rmht"]) [0, 0
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.939 · flag True · coding/kodcode

> pool: def fib(n: int) -> int: """ Computes the n-th Fibonacci number using an iterative approach. Args: n (int): The position in the Fibonacci sequence (0 <= n <= 10,000). Returns: int: The n-th Fibonacci number. Examples: >>> fib(0) 0 >>> fib(1) 1 >>> fib(10) 55 >>> fib(100) 354224848179261915075 """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.906 · flag True · coding/kodcode

> pool: def is_palindrome(s: str) -> bool: """ Checks if the given string is a palindrome using a stack. Ignores spaces, punctuation and is case insensitive. >>> is_palindrome("A man, a plan, a canal: Panama") True >>> is_palindrome("race a car") False >>> is_palindrome(" ") True >>> is_palindrome("Able was I ere I saw Elba") True >>> is_palindrome("No
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.910 · flag True · coding/kodcode

> pool: You are tasked with creating a function `generate_histogram` that generates a histogram to visualize the frequency distribution of data values. This function will utilize the following key libraries: Matplotlib and NumPy. ### Function Signature: ```python def generate_histogram(data, num_bins, xlabel, ylabel, title): pass ``` ### Input Parameters: - `data`: A 1D numpy array containing numeri
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.923 · flag True · coding/kodcode

> pool: def is_palindrome(s: str) -> bool: """ Determines whether the string is a palindrome when considering only the alphanumeric characters and ignoring cases. >>> is_palindrome("A man, a plan, a canal: Panama") True >>> is_palindrome("race a car") False """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.922 · flag True · coding/kodcode

> pool: def remove_vowels(s: str) -> str: """ Write a function that takes a string as input and returns a new string with all vowels removed. >> remove_vowels("aeiouAEIOU") "" >> remove_vowels("Hello, World!") "Hll, Wrld!" """
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.903 · flag True · coding/kodcode

> pool: def is_palindrome(sequence: str | list) -> bool: """ Checks if the given sequence (string or list) is a palindrome. Args: sequence (str | list): The sequence to check. Returns: bool: True if the sequence is a palindrome, False otherwise. Examples: >>> is_palindrome("racecar") == True >>> is_palindrome("hello") == False >>> is_palindrome([1, 2,
>
> bench: (KodCode label)

**kodcode** · kodcode_label  · score 0.940 · flag True · coding/kodcode

> pool: def remove_vowels(input_string: str) -> str: """ Returns a version of the input string with all vowels removed. Vowels considered are both uppercase and lowercase 'a', 'e', 'i', 'o', 'u'. >>> remove_vowels("Hello, World! 123") "Hll, Wrld! 123" >>> remove_vowels("The quick brown fox jumps over the lazy dog.") "Th qck brwn fx jmps vr th lzy dg." """
>
> bench: (KodCode label)

**emb** · HumanEval HumanEval/25#25 · score 0.900 · flag False · coding/kodcode

> pool: class PrimeFactorization: def __init__(self): pass def prime_factors(self, n: int) -> list: """ Efficiently compute the prime factors of a given integer. :param n: int - The number to factorize. :return: list - A list of prime factors in ascending order. >>> pf = PrimeFactorization() >>> pf.prime_factors(100) [2, 2, 5,
>
> bench: from typing import List def factorize(n: int) -> List[int]: """ Return list of prime factors of given integer in the order from smallest to largest. Each of the factors should be listed number of times corresponding to how many times it appeares in factorization. Input number should be equal to the product of all factors >>> factorize(8) [2, 2, 2] >>> factorize(25) [5

**emb** · HumanEval HumanEval/114#114 · score 0.900 · flag False · coding/kodcode

> pool: def smallest_subarray_sum(n: int, arr: List[int]) -> int: """ Finds the smallest sum of any contiguous subarray in the array. :param n: Number of elements in the array :param arr: List of integers :return: Smallest sum of any contiguous subarray >>> smallest_subarray_sum(5, [3, -4, 2, -3, -1]) -6 >>> smallest_subarray_sum(4, [1, 2, 3, 4]) 1 """
>
> bench: def minSubArraySum(nums): """ Given an array of integers nums, find the minimum sum of any non-empty sub-array of nums. Example minSubArraySum([2, 3, 4, 1, 2, 4]) == 1 minSubArraySum([-1, -2, -3]) == -6 """

**emb** · question 111#30 · score 0.900 · flag False · math/geometry

> pool: Calculate the area of a triangle with vertices at $(2,-3)$, $(-4,2)$, and $(3,-7)$.
>
> bench: The vertices of a triangle are at points (0, 0), (-1, 1), and (3, 3). What is the area of the triangle?

**emb** · HumanEval HumanEval/58#58 · score 0.899 · flag False · coding/kodcode

> pool: def find_common_elements(arr1: list, arr2: list) -> list: """ Finds all the common elements between two sorted lists and returns them in a new sorted list. >>> find_common_elements([1, 2, 4, 5, 6], [2, 3, 5, 7]) [2, 5] >>> find_common_elements([10, 20, 30, 40, 50], [15, 25, 35, 45]) [] >>> find_common_elements([7, 8, 9], [7, 8, 9]) [7, 8, 9] >>>
>
> bench: def common(l1: list, l2: list): """Return sorted unique common elements for two lists. >>> common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) [1, 5, 653] >>> common([5, 3, 2, 8], [3, 2]) [2, 3] """

**emb** · HumanEval HumanEval/44#44 · score 0.899 · flag False · coding/kodcode

> pool: def int_to_base(num: int, base: int) -> str: """ Converts an integer to a string representation in a specified base from 2 to 36. >>> int_to_base(5, 2) '101' >>> int_to_base(255, 16) 'FF' >>> int_to_base(-255, 16) '-FF' >>> int_to_base(0, 10) '0' >>> int_to_base(1234, 36) 'YA' >>> int_to_base(-1234, 36) '-YA' """ def base_to_int(str_to_conve
>
> bench: def change_base(x: int, base: int): """Change numerical base of input number x to base. return string representation after the conversion. base numbers are less than 10. >>> change_base(8, 3) '22' >>> change_base(8, 2) '1000' >>> change_base(7, 2) '111' """

**emb** · HumanEval HumanEval/13#13 · score 0.899 · flag False · coding/kodcode

> pool: def gcd(a: int, b: int) -> int: """Returns the greatest common divisor (GCD) of two non-negative integers a and b using the classical Euclidean algorithm. >>> gcd(34, 40) 2 >>> gcd(0, 40) 40 >>> gcd(18, 35) 1 >>> gcd(0, 0) 0 >>> gcd(17, 0) 17 >>> gcd(0, 17) 17 >>> gcd(10**18, 10**18) 10**18 >>> gcd(10**18, 1) 1 """ def gcd_bit(a: int, b: int) -> int:
>
> bench: def greatest_common_divisor(a: int, b: int) -> int: """ Return a greatest common divisor of two integers a and b >>> greatest_common_divisor(3, 5) 1 >>> greatest_common_divisor(25, 15) 5 """

**emb** · question 111#30 · score 0.899 · flag False · math/geometry

> pool: A triangle has vertices at $(1,3)$, $(-2,5)$, and $(4,1)$. What is the area of this triangle?
>
> bench: The vertices of a triangle are at points (0, 0), (-1, 1), and (3, 3). What is the area of the triangle?

**emb** · HumanEval HumanEval/47#47 · score 0.899 · flag False · coding/kodcode

> pool: def calculate_median(numbers: List[int]) -> float: """ Returns the median value of the array of integers. If the list has an even number of elements, the median is the average of the two middle numbers. If the list has an odd number of elements, the median is the middle number. >>> calculate_median([3, 1, 2]) 2 >>> calculate_median([3, 1, 2, 4]) 2.5 >>> calcula
>
> bench: def median(l: list): """Return median of elements in the list l. >>> median([3, 1, 2, 4, 5]) 3 >>> median([-10, 4, 6, 1000, 10, 20]) 15.0 """

**emb** · HumanEval HumanEval/51#51 · score 0.899 · flag False · coding/kodcode

> pool: def remove_vowels(input_string: str) -> str: """ Removes all vowels from the input string and returns the result. Vowels include: 'a', 'e', 'i', 'o', 'u' and their uppercase counterparts. Examples: >>> remove_vowels("Hello World") "Hll Wrld" >>> remove_vowels("AEIOUaeiou") "" >>> remove_vowels("Python") "Pythn" >>> remove_vowels("") "" """
>
> bench: def remove_vowels(text): """ remove_vowels is a function that takes string and returns string without vowels. >>> remove_vowels('') '' >>> remove_vowels("abcdef\nghijklm") 'bcdf\nghjklm' >>> remove_vowels('abcdef') 'bcdf' >>> remove_vowels('aaaaa') '' >>> remove_vowels('aaBAA') 'B' >>> remove_vowels('zbcd') 'zbcd' """

**emb** · HumanEval HumanEval/44#44 · score 0.899 · flag False · coding/kodcode

> pool: def int_to_base(num, base): """ Convert a given integer num to its representation in the specified base. >>> int_to_base(5, 2) == '101' >>> int_to_base(-15, 16) == '-F' >>> int_to_base(255, 16) == 'FF' >>> int_to_base(0, 2) == '0' >>> int_to_base(12345, 36) == '9IX' >>> int_to_base(-255, 16) == '-FF' """ def base_to_int(str_to_convert, base): """ Convert a stri
>
> bench: def change_base(x: int, base: int): """Change numerical base of input number x to base. return string representation after the conversion. base numbers are less than 10. >>> change_base(8, 3) '22' >>> change_base(8, 2) '1000' >>> change_base(7, 2) '111' """

**emb** · HumanEval HumanEval/31#31 · score 0.899 · flag False · coding/kodcode

> pool: def is_prime(n: int) -> bool: """ Determine if a given number n is a prime number or not. Args: n (int): The number to check for primality. Returns: bool: True if the number is prime, False otherwise. Examples: >>> is_prime(2) True >>> is_prime(29) True >>> is_prime(-17) False >>> is_prime(1) False >>> is_prime(100) Fal
>
> bench: def is_prime(n): """Return true if a given number is prime, and false otherwise. >>> is_prime(6) False >>> is_prime(101) True >>> is_prime(11) True >>> is_prime(13441) True >>> is_prime(61) True >>> is_prime(4) False >>> is_prime(1) False """

**emb** · HumanEval HumanEval/44#44 · score 0.898 · flag False · coding/kodcode

> pool: def int_to_base(num: int, base: int) -> str: """ Converts an integer to a string representation in the specified base. >>> int_to_base(5, 2) '101' >>> int_to_base(-255, 16) '-FF' >>> int_to_base(0, 10) '0' """ pass def base_to_int(str_to_convert: str, base: int) -> int: """ Converts a string representation of a number in a specified base back to an integer.
>
> bench: def change_base(x: int, base: int): """Change numerical base of input number x to base. return string representation after the conversion. base numbers are less than 10. >>> change_base(8, 3) '22' >>> change_base(8, 2) '1000' >>> change_base(7, 2) '111' """

**emb** · HumanEval HumanEval/55#55 · score 0.898 · flag False · coding/kodcode

> pool: def find_fibonacci(n: int) -> int: """ Calculate the n-th number in the Fibonacci sequence. Args: n (int): A non-negative integer representing the position in the Fibonacci sequence. Returns: int: The n-th Fibonacci number. Examples: >>> find_fibonacci(0) 0 >>> find_fibonacci(1) 1 >>> find_fibonacci(7) 13 >>> find_fibonacci(10)
>
> bench: def fib(n: int): """Return n-th Fibonacci number. >>> fib(10) 55 >>> fib(1) 1 >>> fib(8) 21 """

**emb** · HumanEval HumanEval/51#51 · score 0.898 · flag False · coding/kodcode

> pool: def remove_vowels(input_string: str) -> str: """ Returns a new string with all vowels removed from the input string. Vowels are (a, e, i, o, u, A, E, I, O, U). All other characters, including punctuation and spaces, remain unchanged. >>> remove_vowels("Hello, World!") == "Hll, Wrld!" >>> remove_vowels(" This is a test. ") == " Ths s tst. " """
>
> bench: def remove_vowels(text): """ remove_vowels is a function that takes string and returns string without vowels. >>> remove_vowels('') '' >>> remove_vowels("abcdef\nghijklm") 'bcdf\nghjklm' >>> remove_vowels('abcdef') 'bcdf' >>> remove_vowels('aaaaa') '' >>> remove_vowels('aaBAA') 'B' >>> remove_vowels('zbcd') 'zbcd' """

**emb** · HumanEval HumanEval/59#59 · score 0.898 · flag False · coding/kodcode

> pool: def findLargestPrimeFactor(n: int) -> int: """ Implement a function that receives a positive integer n and returns its largest prime factor. A prime factor of a number n is a prime number that divides n exactly, without leaving a remainder. Constraints: - 2 ≤ n ≤ 2 x 10^12 Examples: >>> findLargestPrimeFactor(10) == 5 >>> findLargestPrimeFactor(15) == 5
>
> bench: def largest_prime_factor(n: int): """Return the largest prime factor of n. Assume n > 1 and is not a prime. >>> largest_prime_factor(13195) 29 >>> largest_prime_factor(2048) 2 """
