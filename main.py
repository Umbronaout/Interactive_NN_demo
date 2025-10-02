import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy
from PyQt5.QtGui import QPixmap, QPainter, QColor, QPen
from PyQt5.QtCore import Qt, QPoint
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class NeuralNetwork(nn.Module):
    def __init__(self, hidden_layers):
        super(NeuralNetwork, self).__init__()
        
        layers = []
        input_size = 2

        #Cylce trough hidden_layers params
        for size in hidden_layers:
            layers.append(nn.Linear(input_size, size))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            input_size = size
        
        # Red/Blue output
        layers.append(nn.Linear(input_size, 2))
        # Changed - removed Softmax layer
        #layers.append(nn.Softmax(dim=1))

        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)

class DrawingCanvas(QWidget):
    def __init__(self, parent=None):
        super(DrawingCanvas, self).__init__(parent)
        self.red_points = []
        self.blue_points = []
        self.classifications = None

        #Canvas
        self.setMinimumSize(400, 400)
        self.setMaximumSize(400, 400)
        self.canvas = QPixmap(400, 400)
        self.canvas.fill(Qt.white)

        # Mouse
        self.drawing = False
        self.current_color = None
        self.last_point = None
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.canvas)
        
    def mousePressEvent(self, event):
        self.drawing = True
        self.last_point = QPoint(event.x(), event.y())
        
        #red
        if event.button() == Qt.LeftButton:
            self.current_color = QColor(255, 0, 0)
            point = (event.x() / self.width(), event.y() / self.height())
            self.red_points.append(point)
            self.draw_point(event.x(), event.y(), self.current_color)
        
        #blue    
        elif event.button() == Qt.RightButton:
            self.current_color = QColor(0, 0, 255)
            point = (event.x() / self.width(), event.y() / self.height())
            self.blue_points.append(point)
            self.draw_point(event.x(), event.y(), self.current_color)
    
    def mouseReleaseEvent(self, event):
        self.drawing = False
        self.current_color = None
        self.last_point = None    
    
    def draw_point(self, x, y, color):
        painter = QPainter(self.canvas)
        painter.setPen(QPen(color, 5, Qt.SolidLine))
        painter.drawPoint(x, y)
        self.update()    
    
    def mouseMoveEvent(self, event):
        if self.drawing and self.current_color:
            current_point = QPoint(event.x(), event.y())
            
            # Min distance for a new point
            min_distance = 5  # pixels
            if (current_point - self.last_point).manhattanLength() > min_distance:
                normalized_point = (event.x() / self.width(), event.y() / self.height())
                
                # Add to red
                if self.current_color == QColor(255, 0, 0):
                    self.red_points.append(normalized_point)
                else:  # vlue
                    self.blue_points.append(normalized_point)
                
                self.draw_point(event.x(), event.y(), self.current_color)
                self.last_point = current_point
    
    def get_training_data(self):
        # Prepare
        X = []
        y = []
        
        for point in self.red_points:
            X.append(list(point))
            y.append(0)
            
        for point in self.blue_points:
            X.append(list(point))
            y.append(1)
        
        # No pionts
        if not X:
            return None, None

        #  return as a torch tensor   
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    
    def display_classifications(self, model):
        result = QPixmap(self.width(), self.height())
        result.fill(Qt.white)
        
        if model is not None:
            model.eval()
            step = 5
            painter = QPainter(result)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            
            # Classify all pixels
            for x in range(0, self.width(), step):
                for y in range(0, self.height(), step):
                    # Normalize coords
                    normalized_x = x / self.width()
                    normalized_y = y / self.height()
                    
                    # Classify
                    point = torch.tensor([[normalized_x, normalized_y]], dtype=torch.float32)

                    # Changed - applies softmax
                    with torch.no_grad():
                        logits = model(point)
                        probs = F.softmax(logits, dim=1)

                    red_prob = probs[0][0].item()
                    blue_prob = probs[0][1].item()

                    red = int(255 * red_prob)
                    blue = int(255 * blue_prob)
                    
                    # alpha based on probability
                    confidence = max(red_prob, blue_prob)
                    alpha = int(155 * confidence)  # Range from 0-80

                    color = QColor(red, 0, blue, alpha)
                    painter.fillRect(x, y, step, step, color)
            
            painter.end()
            model.train()
        
        # Paint canvas
        self.canvas = result
        painter = QPainter(self.canvas)
        
        # Redraw all points
        painter.setPen(QPen(QColor(255, 0, 0), 5, Qt.SolidLine))
        for x, y in self.red_points:
            painter.drawPoint(int(x * self.width()), int(y * self.height()))
        painter.setPen(QPen(QColor(0, 0, 255), 5, Qt.SolidLine))
        for x, y in self.blue_points:
            painter.drawPoint(int(x * self.width()), int(y * self.height()))
        
        painter.end()
        self.update()
    
    def clear(self):
        self.canvas.fill(Qt.white)
        self.red_points = []
        self.blue_points = []
        self.classifications = None
        self.update()

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        
        self.setWindowTitle("Neural Network Classifier Visualization")
        self.setGeometry(100, 100, 800, 600)
        
        self.model = None
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # Canvas
        self.canvas = DrawingCanvas()
        main_layout.addWidget(self.canvas)
        
        # inputs
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        main_layout.addWidget(control_panel)
        
        # Network
        control_layout.addWidget(QLabel("Hidden Layers (comma-separated sizes):"))
        self.hidden_layers_edit = QLineEdit("4,2")
        control_layout.addWidget(self.hidden_layers_edit)
        self.create_button = QPushButton("Create Network")
        self.create_button.clicked.connect(self.create_network)
        control_layout.addWidget(self.create_button)
        
        # training
        control_layout.addWidget(QLabel("Number of Epochs:"))
        self.epochs_edit = QLineEdit("1000")
        control_layout.addWidget(self.epochs_edit)
        self.train_button = QPushButton("Train Network")
        self.train_button.clicked.connect(self.train_network)
        control_layout.addWidget(self.train_button)
        
        # Status
        self.status_label = QLabel("Ready.")
        control_layout.addWidget(self.status_label)
        
        # Clear button
        self.clear_button = QPushButton("Clear All")
        self.clear_button.clicked.connect(self.clear_all)
        control_layout.addWidget(self.clear_button)
        
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        control_layout.addWidget(spacer)
    
    def create_network(self):
        try:
            hidden_layers_str = self.hidden_layers_edit.text().strip()
            if hidden_layers_str:
                hidden_layers = [int(size) for size in hidden_layers_str.split(',')]
            else:
                hidden_layers = []
                
            self.model = NeuralNetwork(hidden_layers)
            self.status_label.setText(f"Network created with layers: {hidden_layers}")
        except Exception as e:
            self.status_label.setText(f"Error: {str(e)}")
    
    def train_network(self):
        if self.model is None:
            self.status_label.setText("Please, create a network first.")
            return
        
        X, y = self.canvas.get_training_data()
        if X is None or len(X) < 2:
            self.status_label.setText("Need at least one point of each color for training.")
            return
        
        try:
            epochs = int(self.epochs_edit.text())
            optimizer = optim.Adam(self.model.parameters(), lr=0.01, weight_decay=1e-10)
            criterion = nn.CrossEntropyLoss()
            
            for epoch in range(epochs):
                outputs = self.model(X)
                loss = criterion(outputs, y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                if (epoch + 1) % 5 == 0:
                    self.status_label.setText(f"Training: Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
                    QApplication.processEvents()
            
            self.canvas.display_classifications(self.model)
            self.status_label.setText(f"Training completed. Final loss: {loss.item():.4f}")

        except Exception as e:
            self.status_label.setText(f"Error during training: {str(e)}")
    
    def clear_all(self):
        self.canvas.clear()
        self.model = None
        self.status_label.setText("Ready!")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())