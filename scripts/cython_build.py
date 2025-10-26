import sys
import shutil
from pathlib import Path

# Build critical modules with Cython into .pyd, preserving package structure.
# Modules: core/example.py, core/nightking.py, core/ranker.py, core/template/*.py

try:
	from Cython.Build import cythonize
	exceptions = None
except Exception as e:
	exceptions = e


def main():
	root = Path(__file__).resolve().parents[1]
	if exceptions is not None:
		print('[ERROR] Cython is not installed. Please run: pip install cython', file=sys.stderr)
		sys.exit(1)
	# Prepare extension list
	patterns = [
		str(root / 'core' / 'example.py'),
		str(root / 'core' / 'nightking.py'),
		str(root / 'core' / 'ranker.py'),
		str(root / 'core' / 'template' / '*.py'),
	]
	# Build dir
	build_dir = root / 'build_cython'
	if build_dir.exists():
		shutil.rmtree(build_dir)
	build_dir.mkdir(parents=True, exist_ok=True)
	
	# Run cythonize
	exts = cythonize(
		patterns,
		build_dir=str(build_dir),
		compiler_directives={
			'language_level': '3',
			'boundscheck': False,
			'wraparound': False,
		}
	)
	# Trigger build via setuptools
	from distutils.core import setup
	setup(
		name='nr_cython_build',
		ext_modules=exts,
		script_args=['build_ext', '--inplace'],
	)
	print('[OK] Cython build completed. .pyd files emitted alongside sources.')


if __name__ == '__main__':
	main()
