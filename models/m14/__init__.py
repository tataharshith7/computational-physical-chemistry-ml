"""Set CPU limits before importing numerical libraries."""
import os

os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ['OMP_NUM_THREADS'] = os.getenv('M14_THREADS', '8')
