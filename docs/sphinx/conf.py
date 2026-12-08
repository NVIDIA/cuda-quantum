# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import sys
from pygments.lexers.special import TextLexer
import sphinx_rtd_theme
from sphinx.util import logging

sys.path.insert(0, os.path.abspath('_ext'))

# -- Project information -----------------------------------------------------

project = 'NVIDIA CUDA-Q'
copyright = '2026, NVIDIA Corporation & Affiliates'
author = 'NVIDIA Corporation & Affiliates'

# The version info for the project you're documenting, acts as replacement for
# |version| used in various places throughout the docs.

# The short X.Y version.
version = os.getenv("CUDA_QUANTUM_VERSION", "latest")

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    # 'sphinx.ext.imgmath',
    'sphinx.ext.ifconfig',
    'sphinx.ext.autodoc',  # to get documentation from python doc comments
    'sphinx.ext.autosummary',
    'sphinx.ext.autosectionlabel',
    'sphinx.ext.doctest',  # test example codes in docs
    'sphinx.ext.extlinks',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'sphinx.ext.napoleon',  # support google/numpy style docstrings
    #'sphinx.ext.linkcode',
    'sphinx_reredirects',
    'community_projects',  # discovers projects under community/
    'breathe',
    'sphinx_tags',
    'enum_tools.autoenum',  # for pretty-print Python enums
    'myst_parser',  # for including markdown files
    'sphinx_inline_tabs',  # showing code blocks in multiple languages
    'nbsphinx',  # for supporting jupyter notebooks
    'sphinx_copybutton',  # allows for copy/paste of code cells
    "sphinx_gallery.load_style",
    "IPython.sphinxext.ipython_console_highlighting",
]

html_static_path = ['_static']
html_js_files = ['filter.js']
# Disable source links in the HTML output.
html_show_sourcelink = False

# Enable dynamic filtering in sphinx-needs
needs_include_needs = True  # Enable needs processing
needs_types = [{
    'directive': 'notebook',
    'title': 'Notebook',
    'prefix': 'NB_',
    'color': '#BFD8D2',
    'style': 'node'
}]

tags_create_tags = True  # Automatically generate tag pages
nbsphinx_allow_errors = False

needs_extra_options = ['description', 'nb_links']

nbsphinx_thumbnails = {
    # Default thumbnail if the notebook does not define a cell tag to specify the thumbnail.
    # See also: https://nbsphinx.readthedocs.io/en/latest/subdir/gallery.html
    '**': '_static/cuda_quantum_icon.svg',
    'examples/python/tutorials/hybrid_qnns': '_images/hybrid.png',
    'examples/python/tutorials/multi_gpu_workflows': '_images/circsplit.png',
}

imgmath_latex_preamble = r'\usepackage{braket}'

imgmath_image_format = 'svg'
imgmath_font_size = 14
#imgmath_dvipng_args = ['-gamma', '1.5', '-D', '110', '-bg', 'Transparent']

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    '_doxygen/**', '_static/**', '_tags/**', '_templates/**',
    '**/__pycache__/**', 'using/extending/_noise.rst', '.DS_Store',
    'examples/python/building_kernels.ipynb',
    'examples/python/measuring_kernels.ipynb',
    'examples/python/executing_kernels.ipynb', 'examples/python/operators.ipynb',
    'community/README.md',
    'examples/plugins/README.md', 'examples/plugins/mock_rest/README.md',
    'examples/plugins/mlir_extension/README.md',
    'examples/python/dynamics/benchmarks/README.md',
    # Staged copies of realtime/docs, included by the using/realtime pages.
    '_mdgen/realtime/**',
]

compiler_developer_docs = (
    os.getenv('CUDAQ_BUILD_COMPILER_DEVELOPER_DOCS') == '1'
)

if compiler_developer_docs:
    tags.add('compiler_developer_docs')
    rst_epilog = '''
.. |CUDA-Q dialect documentation| replace:: :doc:`CUDA-Q dialect documentation </using/extending/compiler/dialect_reference>`
.. |compiler pass development guide| replace:: :doc:`compiler pass development guide </using/extending/compiler/mlir_pass>`
.. |available compiler passes| replace:: :doc:`available compiler passes </using/extending/compiler/available_passes>`
'''
else:
    rst_epilog = '''
.. |CUDA-Q dialect documentation| replace:: CUDA-Q dialect documentation
.. |compiler pass development guide| replace:: compiler pass development guide
.. |available compiler passes| replace:: available compiler passes
'''
    exclude_patterns.extend([
        'using/extending/compiler/mlir_pass.rst',
        'using/extending/compiler/available_passes.md',
        'using/extending/compiler/dialect_reference.rst',
        '_mdgen/Dialects/**',
        '_mdgen/Transforms.md',
        '_mdgen/CodeGenPasses.md',
    ])

# The reST default role (used for this markup: `text`) to use for all documents.
default_role = 'code'  # NOTE: the following may be a better choice to error on the side of flagging anything that is referenced but but not declared
#default_role = 'cpp:any' # see https://www.sphinx-doc.org/en/master/usage/restructuredtext/domains.html#cross-referencing

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'lightbulb'

# autosummary is buggy: this must be py instead of cpp so that the domain setting
# can be propagated to the autogen'd rst files.
# primary_domain = 'py'

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'
html_theme_path = [sphinx_rtd_theme.get_html_theme_path()]

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": False,
    "prev_next_buttons_location": "both",
    "style_nav_header_background":
        "#76b900"  # Set upper left search bar to NVIDIA green
}

html_css_files = ['_static/cudaq_override.css', 'custom.css']

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# Output file base name for HTML help builder.
htmlhelp_basename = 'cudaqDoc'


# Sphinx emits external toctree links verbatim on every page.
# Resolve the separately built Logical docs relative to each page (#5471).
_LOGICAL_TOCTREE_HREF = 'href="./preview/logical/index.html#http://"'


def _fix_logical_sidebar_link(app, pagename, templatename, context, doctree):
    toctree = context.get('toctree')
    if toctree is None:
        return
    href = 'href="{}"'.format(context['pathto']('preview/logical/index.html',
                                                1))

    def fixed_toctree(*args, **kwargs):
        tree = toctree(*args, **kwargs)
        if pagename == app.config.root_doc and _LOGICAL_TOCTREE_HREF not in tree:
            logging.getLogger(__name__).warning(
                'CUDA-Q Logical toctree link does not match '
                '_LOGICAL_TOCTREE_HREF in conf.py.',
                location=(pagename, None))
        return tree.replace(_LOGICAL_TOCTREE_HREF, href)

    context['toctree'] = fixed_toctree


def setup(app):
    app.add_lexer('mlir', TextLexer)
    app.add_css_file('cudaq_override.css')
    app.connect('html-page-context', _fix_logical_sidebar_link)


# -- Options for BREATHE -------------------------------------------------

breathe_projects = {"cudaq": "_doxygen/xml"}

breathe_default_project = "cudaq"

breathe_show_enumvalue_initializer = True

# -- Other options -------------------------------------------------

autosummary_generate = True

# This is unfortunately not sufficient for docs generation, due to the use of Union type;
# see also https://github.com/sphinx-doc/sphinx/issues/11211.
# autodoc_mock_imports = ['cuquantum', 'cupy']

# Prefer the inventories build_docs.sh fetched, falling back to the network.
# Without this a transient outage upstream fails the whole -W build.
_inventory_dir = os.environ.get('CUDAQ_INTERSPHINX_INVENTORIES')


def _inventory(name):
    if _inventory_dir:
        path = os.path.join(_inventory_dir, name + '.inv')
        if os.path.isfile(path):
            return (path, None)
    return None


intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', _inventory('python')),
    'numpy': ('https://numpy.org/doc/stable/', _inventory('numpy')),
}

redirects = {
    "backends/dynamics": "../dynamics.html",
    "versions": "../latest/releases.html",
    "using/extending/cudaq_ir": "compiler/cudaq_ir.html",
    "using/extending/mlir_pass": "compiler/pass_plugins.html",
}

nitpick_ignore = [
    ('cpp:identifier', 'GlobalRegisterName'),
    ('cpp:identifier', 'CountsDictionary::iterator'),
    ('cpp:identifier', 'CountsDictionary::const_iterator'),
    ('cpp:identifier', 'State'),
    ('cpp:identifier', 'pauli'),
    ('cpp:identifier', 'Job'),
    ('cpp:identifier', 'mlir'),
    ('cpp:identifier', 'mlir::Value'),
    ('cpp:identifier', 'mlir::Type'),
    ('cpp:identifier', 'mlir::MLIRContext'),
    ('cpp:identifier', 'mlir::ImplicitLocOpBuilder'),
    ('cpp:identifier', 'BinarySymplecticForm'),
    ('cpp:identifier', 'CountsDictionary'),
    ('cpp:identifier', 'QuakeValueOrNumericType'),
    ('cpp:identifier', 'cudaq::ctrl'),
    ('py:class', 'function'),
    ('py:class', 'type'),
    ('py:class', 'numpy.ndarray[]'),
    # numpy documents NDArray as py:data, so the py:class reference that
    # autodoc generates for the annotation cannot resolve via intersphinx
    ('py:class', 'NDArray'),
    ('py:class', 'numpy.typing.NDArray'),
    # FIXME: remove these after adding proper documentation
    # (also reexamine why some of the ones above are ignored)
    ('py:class', 'cudaq::sum_op<cudaq::spin_handler>'),
    ('py:class', 'SpinOperatorTerm'),
    ('cpp:identifier', 'cudaq::detail'),
    ('cpp:identifier', 'cudaq::detail::EigenSparseMatrix'),
    ('cpp:identifier', 'detail'),
    ('cpp:identifier', 'detail::NoisePoint'),
    ('cpp:identifier', 'CompileTarget'),
    ('cpp:identifier', 'sample_policy'),
    ('py:class', 'optional'),
    ('py:class', 'State'),
    ('py:class', 'Kernel'),
    ('py:class', 'QuakeValue'),
    ('py:class', 'SampleResult'),
    # nanobind generates RST function directives whose description text gets
    # misinterpreted as py:class cross-references in nitpick mode
    ('py:class', 'Convert spin_op to JSON string'),
    ('py:class', 'Checks if all operators in the product are the identity. Note'),
]

suppress_warnings = ["myst.duplicate_def", "ref.ref"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2
copybutton_copy_empty_lines = False
