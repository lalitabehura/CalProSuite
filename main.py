"""
Universal STEM Calculator - Enhanced Python + PySide6 starter app
New features:
 - Variable assignment (x = 2.5)
 - Memory (M+, M-, MR, MC)
 - Multiple function plotting (separate by ';' or newline)
 - Save graph as PNG
 - Toggle grid
 - Interactive coordinate display (click on plot)
 - Export history to CSV
 - Copy results to clipboard
 - Evaluate on Enter key
 - Better error handling and UI polish
"""

import sys
import csv
import traceback
from functools import partial

from PySide6 import QtCore, QtWidgets
from PySide6.QtGui import QKeySequence, QAction
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QTabWidget, QTextEdit, QLabel, QListWidget,
    QFileDialog, QStatusBar
)
from PySide6.QtCore import Qt, QMimeData

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import sympy as sp

# ---------------------------
# Calculator engine functions
# ---------------------------

# Create common SymPy symbol used when lambdifying / parsing
x = sp.symbols('x')

def safe_sympify(expr_str, local_dict=None):
    """
    Sympify expression safely, replacing caret -> ** and using provided locals (variables)
    """
    s = expr_str.replace('^', '**').strip()
    if s == "":
        raise ValueError("Empty expression")
    return sp.sympify(s, locals=(local_dict or {}), evaluate=True)

def safe_eval_expr(expr_str, local_vars=None):
    """
    Evaluate mathematical expression using SymPy for safety & symbolic support.
    Returns numeric value (float) when possible, else a pretty SymPy result.
    Accepts a dict local_vars mapping variable names to SymPy values.
    """
    expr_str = expr_str.strip()
    if expr_str == "":
        raise ValueError("Empty expression")

    try:
        expr = safe_sympify(expr_str, local_dict=local_vars)
        # If expression has free symbols, return the sympy expression (with variables)
        if expr.free_symbols:
            return expr
        else:
            return sp.N(expr)
    except Exception as e:
        raise ValueError(f"Failed to parse expression: {e}")

# CAS helpers reuse sympy functions (kept for convenience)
def cas_simplify(expr_str, local_vars=None):
    expr = safe_sympify(expr_str, local_dict=local_vars)
    return sp.simplify(expr)

def cas_solve(expr_str, local_vars=None):
    s = expr_str.replace('^', '**')
    if '=' in s:
        left, right = s.split('=', 1)
        eq = sp.Eq(safe_sympify(left, local_vars), safe_sympify(right, local_vars))
        sol = sp.solve(eq)
    else:
        sol = sp.solve(safe_sympify(s, local_vars))
    return sol

def cas_diff(expr_str, var='x', local_vars=None):
    expr = safe_sympify(expr_str, local_dict=local_vars)
    v = sp.symbols(var)
    return sp.diff(expr, v)

def cas_integrate(expr_str, var='x', local_vars=None):
    expr = safe_sympify(expr_str, local_dict=local_vars)
    v = sp.symbols(var)
    return sp.integrate(expr, v)

# ---------------------------
# UI Components
# ---------------------------

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=6, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)
        self.setParent(parent)

class CASWidget(QWidget):
    def __init__(self, add_history_callback, local_vars_getter):
        super().__init__()
        self.add_history = add_history_callback
        self.get_local_vars = local_vars_getter
        layout = QVBoxLayout()
        self.setLayout(layout)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Enter expression e.g. simplify((x^2-1)/(x-1)), solve(x^2-4=0), diff(sin(x)*x**2)")
        layout.addWidget(self.input)

        btn_layout = QHBoxLayout()
        btn_simplify = QPushButton("Simplify")
        btn_simplify.clicked.connect(self.on_simplify)
        btn_layout.addWidget(btn_simplify)

        btn_solve = QPushButton("Solve")
        btn_solve.clicked.connect(self.on_solve)
        btn_layout.addWidget(btn_solve)

        btn_diff = QPushButton("Derivative")
        btn_diff.clicked.connect(self.on_diff)
        btn_layout.addWidget(btn_diff)

        btn_int = QPushButton("Integrate")
        btn_int.clicked.connect(self.on_int)
        btn_layout.addWidget(btn_int)

        layout.addLayout(btn_layout)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output)

    def on_simplify(self):
        expr = self.input.text()
        try:
            res = cas_simplify(expr, self.get_local_vars())
            self.output.setPlainText(str(res))
            self.add_history(f"simplify({expr})", str(res))
        except Exception as e:
            self.output.setPlainText("ERROR: " + str(e))

    def on_solve(self):
        expr = self.input.text()
        try:
            res = cas_solve(expr, self.get_local_vars())
            self.output.setPlainText(str(res))
            self.add_history(f"solve({expr})", str(res))
        except Exception as e:
            self.output.setPlainText("ERROR: " + str(e))

    def on_diff(self):
        expr = self.input.text()
        try:
            res = cas_diff(expr, local_vars=self.get_local_vars())
            self.output.setPlainText(str(res))
            self.add_history(f"diff({expr})", str(res))
        except Exception as e:
            self.output.setPlainText("ERROR: " + str(e))

    def on_int(self):
        expr = self.input.text()
        try:
            res = cas_integrate(expr, local_vars=self.get_local_vars())
            self.output.setPlainText(str(res))
            self.add_history(f"integrate({expr})", str(res))
        except Exception as e:
            self.output.setPlainText("ERROR: " + str(e))

class CalculatorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Universal STEM Calculator (Enhanced)")
        self.setMinimumSize(1000, 650)

        # persistent state
        self._history = []
        self._user_vars = {}   # variable name -> sympy expression/value
        self._memory = 0.0

        # main layout
        main_widget = QWidget()
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self.make_standard_tab(), "Standard")
        self.tabs.addTab(self.make_scientific_tab(), "Scientific")
        self.tabs.addTab(self.make_graph_tab(), "Graphing")
        self.tabs.addTab(self.make_cas_tab(), "CAS")
        main_layout.addWidget(self.tabs, 3)

        # Side panel for history & variables
        side = QVBoxLayout()
        side_label = QLabel("History")
        side.addWidget(side_label)
        self.history_list = QListWidget()
        self.history_list.itemDoubleClicked.connect(self.on_history_double)
        side.addWidget(self.history_list)

        btn_clear = QPushButton("Clear History")
        btn_clear.clicked.connect(self.clear_history)
        side.addWidget(btn_clear)

        export_btn = QPushButton("Export History CSV")
        export_btn.clicked.connect(self.export_history)
        side.addWidget(export_btn)

        side.addSpacing(10)
        side.addWidget(QLabel("Variables (double-click to copy into input)"))
        self.vars_list = QListWidget()
        self.vars_list.itemDoubleClicked.connect(self.on_var_double)
        side.addWidget(self.vars_list)
        btn_clear_vars = QPushButton("Clear Variables")
        btn_clear_vars.clicked.connect(self.clear_vars)
        side.addWidget(btn_clear_vars)

        side.addStretch()
        main_layout.addLayout(side, 1)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self._set_status("Ready")

        # Menus & shortcuts
        self._create_actions()

        # update variable view initially
        self._refresh_vars_list()

    def _create_actions(self):
        # Copy last result action (Ctrl+C)
        copy_result = QAction("Copy Last Result", self)
        copy_result.setShortcut(QKeySequence.Copy)
        copy_result.triggered.connect(self.copy_last_result)
        self.addAction(copy_result)

    def _set_status(self, txt, timeout=4000):
        self.status.showMessage(txt, timeout)

    # ----------------------
    # Standard Tab
    # ----------------------
    def make_standard_tab(self):
        w = QWidget()
        layout = QVBoxLayout()
        w.setLayout(layout)

        # Display for built-in keypad
        self.display_std = QLineEdit()
        self.display_std.setReadOnly(True)
        self.display_std.setAlignment(Qt.AlignRight)
        self.display_std.setFixedHeight(42)
        layout.addWidget(self.display_std)

        # Grid of buttons
        grid = QtWidgets.QGridLayout()
        buttons = [
            ('7',0,0),('8',0,1),('9',0,2),('/',0,3),('MC',0,4),
            ('4',1,0),('5',1,1),('6',1,2),('*',1,3),('M+',1,4),
            ('1',2,0),('2',2,1),('3',2,2),('-',2,3),('M-',2,4),
            ('0',3,0),('.',3,1),('=',3,2),('+',3,3),('MR',3,4),
        ]
        for (text,row,col) in buttons:
            btn = QPushButton(text)
            btn.setFixedSize(70,48)
            grid.addWidget(btn, row, col)
            if text == '=':
                btn.clicked.connect(self.evaluate_standard)
            elif text == 'M+':
                btn.clicked.connect(self.memory_add)
            elif text == 'M-':
                btn.clicked.connect(self.memory_sub)
            elif text == 'MR':
                btn.clicked.connect(self.memory_recall)
            elif text == 'MC':
                btn.clicked.connect(self.memory_clear)
            else:
                btn.clicked.connect(partial(self.std_append, text))
        layout.addLayout(grid)

        # Input area (allows variable assignment like a = 2)
        self.input_std = QLineEdit()
        self.input_std.setPlaceholderText("Type expression or assignment (e.g. a = 2; 2*sin(pi/4) )")
        self.input_std.returnPressed.connect(self.evaluate_standard)
        layout.addWidget(self.input_std)

        # evaluate + copy result buttons
        h = QHBoxLayout()
        btn_eval = QPushButton("Evaluate")
        btn_eval.clicked.connect(self.evaluate_standard)
        h.addWidget(btn_eval)
        btn_copy = QPushButton("Copy Result")
        btn_copy.clicked.connect(self.copy_last_result)
        h.addWidget(btn_copy)
        layout.addLayout(h)

        return w

    def std_append(self, ch):
        cur = self.display_std.text()
        self.display_std.setText(cur + ch)

    def evaluate_standard(self):
        expr = self.input_std.text().strip() or self.display_std.text().strip()
        if not expr:
            return
        # handle multiple statements separated by ';'
        parts = [p.strip() for p in expr.split(';') if p.strip()]
        last_out = None
        try:
            for part in parts:
                # assignment detection: var = expr
                if '=' in part and not part.startswith('solve(') and not part.startswith('diff(') and not part.startswith('integrate('):
                    left, right = part.split('=',1)
                    varname = left.strip()
                    if not varname.isidentifier():
                        raise ValueError(f"Invalid variable name: '{varname}'")
                    # evaluate right-hand side with current variables
                    val = safe_eval_expr(right, local_vars=self._user_vars)
                    # store sympy expression (numeric or symbolic)
                    self._user_vars[varname] = sp.sympify(val)
                    self._refresh_vars_list()
                    last_out = f"{varname} = {val}"
                    self.add_history(part, last_out)
                    self._set_status(f"Assigned {varname}")
                else:
                    res = safe_eval_expr(part, local_vars=self._user_vars)
                    last_out = str(res)
                    self.add_history(part, last_out)
                    # show last numeric result in display if numeric
                    self.display_std.setText(last_out)
                    self._set_status("Evaluated")
            # store last output for copy/memory usage
            self._last_result = last_out
        except Exception as e:
            self.display_std.setText("ERROR")
            self.add_history(expr, f"ERROR: {e}")
            self._set_status(f"Error: {e}", timeout=8000)

    # ----------------------
    # Memory functions
    # ----------------------
    def memory_add(self):
        try:
            v = float(self._last_result) if hasattr(self, '_last_result') else 0.0
            self._memory += v
            self._set_status(f"Memory += {v}  (Memory={self._memory})")
        except Exception:
            self._set_status("Memory add failed (no numeric result)")

    def memory_sub(self):
        try:
            v = float(self._last_result) if hasattr(self, '_last_result') else 0.0
            self._memory -= v
            self._set_status(f"Memory -= {v}  (Memory={self._memory})")
        except Exception:
            self._set_status("Memory sub failed (no numeric result)")

    def memory_recall(self):
        self.input_std.setText(str(self._memory))
        self._set_status("Recalled memory")

    def memory_clear(self):
        self._memory = 0.0
        self._set_status("Memory cleared")

    def copy_last_result(self):
        if not hasattr(self, '_last_result') or self._last_result is None:
            self._set_status("No result to copy")
            return
        clipboard = QApplication.clipboard()
        clipboard.setText(str(self._last_result))
        self._set_status("Result copied to clipboard")

    # ----------------------
    # Scientific Tab
    # ----------------------
    def make_scientific_tab(self):
        w = QWidget()
        layout = QVBoxLayout()
        w.setLayout(layout)

        self.display_sci = QLineEdit()
        self.display_sci.setReadOnly(True)
        self.display_sci.setAlignment(Qt.AlignRight)
        self.display_sci.setFixedHeight(40)
        layout.addWidget(self.display_sci)

        inp = QLineEdit()
        inp.setPlaceholderText("Type scientific expression, use sin(), cos(), log(), sqrt(), pi, E, or variables.")
        inp.returnPressed.connect(lambda: self._eval_scientific(inp))
        layout.addWidget(inp)
        btn = QPushButton("Evaluate")
        btn.clicked.connect(lambda: self._eval_scientific(inp))
        layout.addWidget(btn)

        # quick functions
        quick_layout = QHBoxLayout()
        for name in ("sin(", "cos(", "tan(", "log(", "ln(", "sqrt(", "pi", "E", "abs("):
            b = QPushButton(name)
            b.clicked.connect(partial(self._sci_quick, inp, name))
            quick_layout.addWidget(b)
        layout.addLayout(quick_layout)

        # copy button
        btn_copy = QPushButton("Copy Result")
        btn_copy.clicked.connect(self.copy_last_result)
        layout.addWidget(btn_copy)

        return w

    def _sci_quick(self, inp_widget, text):
        cur = inp_widget.text()
        inp_widget.setText(cur + text)

    def _eval_scientific(self, inp_widget):
        expr = inp_widget.text()
        try:
            res = safe_eval_expr(expr, local_vars=self._user_vars)
            self.add_history(expr, str(res))
            self.display_sci.setText(str(res))
            self._last_result = str(res)
            self._set_status("Scientific evaluated")
        except Exception as e:
            self.display_sci.setText("ERROR")
            self.add_history(expr, f"ERROR: {e}")
            self._set_status(f"Error: {e}", timeout=8000)

    # ----------------------
    # Graphing Tab
    # ----------------------
    def make_graph_tab(self):
        w = QWidget()
        layout = QVBoxLayout()
        w.setLayout(layout)

        # input area
        h = QHBoxLayout()
        self.graph_input = QLineEdit()
        self.graph_input.setPlaceholderText("Enter function(s) of x. Multiple functions: separate by ';' or newline")
        h.addWidget(self.graph_input)
        btn_plot = QPushButton("Plot")
        btn_plot.clicked.connect(self.on_plot)
        h.addWidget(btn_plot)

        btn_save = QPushButton("Save PNG")
        btn_save.clicked.connect(self.save_plot)
        h.addWidget(btn_save)

        self.grid_toggle = QPushButton("Toggle Grid")
        self.grid_toggle.setCheckable(True)
        self.grid_toggle.setChecked(True)
        self.grid_toggle.clicked.connect(self._toggle_grid)
        h.addWidget(self.grid_toggle)

        layout.addLayout(h)

        # canvas
        self.canvas = MplCanvas(self, width=6, height=4, dpi=100)
        layout.addWidget(self.canvas)

        # connect click event for coordinates
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)

        # range controls
        rng_layout = QHBoxLayout()
        rng_layout.addWidget(QLabel("x min:"))
        self.xmin = QLineEdit("-10")
        self.xmin.setFixedWidth(80)
        rng_layout.addWidget(self.xmin)
        rng_layout.addWidget(QLabel("x max:"))
        self.xmax = QLineEdit("10")
        self.xmax.setFixedWidth(80)
        rng_layout.addWidget(self.xmax)
        rng_layout.addStretch()
        layout.addLayout(rng_layout)

        return w

    def _toggle_grid(self):
        self._set_status("Grid " + ("ON" if self.grid_toggle.isChecked() else "OFF"))
        # redrawing happens on next plot; keep current grid state by replotting if data exists
        # (we don't store plot data long-term here)

    def on_plot(self):
        expr_text = self.graph_input.text().strip()
        if not expr_text:
            return

        # allow multiple functions separated by ; or newline
        func_texts = [f.strip() for part in expr_text.split(';') for f in part.splitlines() if f.strip()]

        try:
            xmin = float(self.xmin.text())
            xmax = float(self.xmax.text())
            if xmin >= xmax:
                raise ValueError("xmin must be less than xmax")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Range error", f"Invalid range: {e}")
            return

        xs = np.linspace(xmin, xmax, 1000)
        self.canvas.axes.clear()
        plotted_any = False
        for idx, ft in enumerate(func_texts):
            try:
                symexpr = safe_sympify(ft, local_dict=self._user_vars)
                f = sp.lambdify(x, symexpr, modules=["numpy", "math"])
                ys = f(xs)
            except Exception:
                # fallback elementwise numeric evaluate
                try:
                    symexpr = safe_sympify(ft, local_dict=self._user_vars)
                    ys = np.array([float(symexpr.subs({x: float(xx)})) for xx in xs])
                except Exception as e:
                    QtWidgets.QMessageBox.warning(self, "Parse error", f"Failed to parse function '{ft}': {e}")
                    continue

            # plot with label
            label = ft
            self.canvas.axes.plot(xs, ys, label=label)
            plotted_any = True

        if not plotted_any:
            self._set_status("Nothing plotted")
            return

        self.canvas.axes.axhline(0, color='gray', linewidth=0.5)
        self.canvas.axes.axvline(0, color='gray', linewidth=0.5)
        if self.grid_toggle.isChecked():
            self.canvas.axes.grid(True)
        else:
            self.canvas.axes.grid(False)
        self.canvas.axes.legend()
        self.canvas.draw()

        self.add_history(f"plot: {expr_text}", f"x range [{xmin}, {xmax}]")
        self._set_status("Plotted functions")

    def save_plot(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Save plot as PNG", "", "PNG files (*.png);;All Files (*)")
        if not fname:
            return
        try:
            self.canvas.figure.savefig(fname)
            self._set_status(f"Saved plot to {fname}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Save error", f"Failed to save plot: {e}")

    def _on_plot_click(self, event):
        if event.xdata is None or event.ydata is None:
            return
        self._set_status(f"Clicked at x={event.xdata:.4g}, y={event.ydata:.4g}")

    # ----------------------
    # CAS Tab
    # ----------------------
    def make_cas_tab(self):
        # pass getter for local_vars so CAS can evaluate with assigned variables
        return CASWidget(self.add_history, local_vars_getter=lambda: self._user_vars)

    # ----------------------
    # History & Vars helpers
    # ----------------------
    def add_history(self, input_text, output_text):
        entry = f"{input_text}  →  {output_text}"
        self._history.append(entry)
        self.history_list.addItem(entry)

    def clear_history(self):
        self._history.clear()
        self.history_list.clear()
        self._set_status("History cleared")

    def export_history(self):
        if not self._history:
            self._set_status("No history to export")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Export history CSV", "", "CSV files (*.csv);;All Files (*)")
        if not fname:
            return
        try:
            with open(fname, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["input", "output"])
                for item in self._history:
                    if '→' in item:
                        left, right = item.split('→', 1)
                        writer.writerow([left.strip(), right.strip()])
                    else:
                        writer.writerow([item, ""])
            self._set_status(f"History exported to {fname}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Export error", f"Failed to export history: {e}")

    def _refresh_vars_list(self):
        self.vars_list.clear()
        for k, v in sorted(self._user_vars.items()):
            self.vars_list.addItem(f"{k} = {sp.N(v)}")

    def on_var_double(self, item):
        txt = item.text()
        if '=' in txt:
            left, right = txt.split('=', 1)
            name = left.strip()
            self.input_std.setText(name + " = ")
            self.tabs.setCurrentIndex(0)

    def clear_vars(self):
        self._user_vars.clear()
        self._refresh_vars_list()
        self._set_status("Variables cleared")

    def on_history_double(self, item):
        txt = item.text()
        if '→' in txt:
            left, right = txt.split('→', 1)
            self.input_std.setText(left.strip())
            # switch to Standard tab
            self.tabs.setCurrentIndex(0)

# ---------------------------
# Application entry point
# ---------------------------

def main():
    app = QApplication(sys.argv)
    win = CalculatorApp()
    win.show()
    try:
        sys.exit(app.exec())
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    main()
