import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class Product:
    id: str
    name: str
    category: str
    unit_price: float
    supplier: str
    reorder_level: int
    max_stock: int

@dataclass
class Transaction:
    id: str
    product_id: str
    transaction_type: str  # 'in', 'out', 'adjustment'
    quantity: int
    unit_price: float
    timestamp: datetime
    notes: str = ""

class InventoryManager:
    def __init__(self):
        self.products: Dict[str, Product] = {}
        self.current_stock: Dict[str, int] = {}
        self.transactions: List[Transaction] = []
        self.transaction_counter = 1
    
    def add_product(self, product: Product):
        self.products[product.id] = product
        if product.id not in self.current_stock:
            self.current_stock[product.id] = 0
    
    def stock_in(self, product_id: str, quantity: int, unit_price: float, notes: str = ""):
        if product_id not in self.products:
            raise ValueError(f"Product {product_id} not found")
        
        transaction = Transaction(
            id=f"TXN_{self.transaction_counter:06d}",
            product_id=product_id,
            transaction_type="in",
            quantity=quantity,
            unit_price=unit_price,
            timestamp=datetime.now(),
            notes=notes
        )
        
        self.transactions.append(transaction)
        self.current_stock[product_id] += quantity
        self.transaction_counter += 1
        
        return transaction.id
    
    def stock_out(self, product_id: str, quantity: int, notes: str = ""):
        if product_id not in self.products:
            raise ValueError(f"Product {product_id} not found")
        
        if self.current_stock[product_id] < quantity:
            raise ValueError(f"Insufficient stock. Available: {self.current_stock[product_id]}")
        
        transaction = Transaction(
            id=f"TXN_{self.transaction_counter:06d}",
            product_id=product_id,
            transaction_type="out",
            quantity=quantity,
            unit_price=self.products[product_id].unit_price,
            timestamp=datetime.now(),
            notes=notes
        )
        
        self.transactions.append(transaction)
        self.current_stock[product_id] -= quantity
        self.transaction_counter += 1
        
        return transaction.id
    
    def adjust_stock(self, product_id: str, new_quantity: int, notes: str = ""):
        if product_id not in self.products:
            raise ValueError(f"Product {product_id} not found")
        
        current = self.current_stock[product_id]
        adjustment = new_quantity - current
        
        transaction = Transaction(
            id=f"TXN_{self.transaction_counter:06d}",
            product_id=product_id,
            transaction_type="adjustment",
            quantity=adjustment,
            unit_price=self.products[product_id].unit_price,
            timestamp=datetime.now(),
            notes=notes
        )
        
        self.transactions.append(transaction)
        self.current_stock[product_id] = new_quantity
        self.transaction_counter += 1
        
        return transaction.id
    
    def get_current_stock(self) -> pd.DataFrame:
        data = []
        for product_id, quantity in self.current_stock.items():
            product = self.products[product_id]
            data.append({
                'product_id': product_id,
                'name': product.name,
                'category': product.category,
                'current_stock': quantity,
                'unit_price': product.unit_price,
                'total_value': quantity * product.unit_price,
                'reorder_level': product.reorder_level,
                'needs_reorder': quantity <= product.reorder_level
            })
        
        return pd.DataFrame(data)
    
    def get_transactions_df(self) -> pd.DataFrame:
        if not self.transactions:
            return pd.DataFrame()
        
        data = []
        for txn in self.transactions:
            product = self.products[txn.product_id]
            data.append({
                'transaction_id': txn.id,
                'product_id': txn.product_id,
                'product_name': product.name,
                'category': product.category,
                'type': txn.transaction_type,
                'quantity': txn.quantity,
                'unit_price': txn.unit_price,
                'total_value': txn.quantity * txn.unit_price,
                'timestamp': txn.timestamp,
                'notes': txn.notes
            })
        
        return pd.DataFrame(data)
    
    def get_low_stock_items(self) -> pd.DataFrame:
        stock_df = self.get_current_stock()
        return stock_df[stock_df['needs_reorder']].copy()

class TrendAnalyzer:
    def __init__(self, inventory_manager: InventoryManager):
        self.inventory = inventory_manager
    
    def analyze_stock_trends(self, days: int = 30) -> pd.DataFrame:
        transactions_df = self.inventory.get_transactions_df()
        if transactions_df.empty:
            return pd.DataFrame()
        
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_transactions = transactions_df[transactions_df['timestamp'] >= cutoff_date].copy()
        
        daily_stats = recent_transactions.groupby([
            recent_transactions['timestamp'].dt.date,
            'product_id'
        ]).agg({
            'quantity': ['sum', 'count'],
            'total_value': 'sum'
        }).reset_index()
        
        daily_stats.columns = ['date', 'product_id', 'net_quantity', 'transaction_count', 'total_value']
        
        return daily_stats
    
    def calculate_turnover_rate(self, product_id: str, days: int = 30) -> float:
        transactions_df = self.inventory.get_transactions_df()
        if transactions_df.empty:
            return 0.0
        
        cutoff_date = datetime.now() - timedelta(days=days)
        product_transactions = transactions_df[
            (transactions_df['product_id'] == product_id) & 
            (transactions_df['timestamp'] >= cutoff_date) &
            (transactions_df['type'] == 'out')
        ]
        
        total_sold = product_transactions['quantity'].sum()
        current_stock = self.inventory.current_stock.get(product_id, 0)
        
        if current_stock == 0:
            return float('inf') if total_sold > 0 else 0.0
        
        return total_sold / current_stock
    
    def forecast_demand(self, product_id: str, days: int = 30) -> Dict:
        transactions_df = self.inventory.get_transactions_df()
        if transactions_df.empty:
            return {'daily_avg': 0, 'weekly_forecast': 0, 'monthly_forecast': 0}
        
        cutoff_date = datetime.now() - timedelta(days=days)
        product_out = transactions_df[
            (transactions_df['product_id'] == product_id) & 
            (transactions_df['timestamp'] >= cutoff_date) &
            (transactions_df['type'] == 'out')
        ]
        
        if product_out.empty:
            return {'daily_avg': 0, 'weekly_forecast': 0, 'monthly_forecast': 0}
        
        daily_sales = product_out.groupby(product_out['timestamp'].dt.date)['quantity'].sum()
        daily_avg = daily_sales.mean()
        
        return {
            'daily_avg': round(daily_avg, 2),
            'weekly_forecast': round(daily_avg * 7, 2),
            'monthly_forecast': round(daily_avg * 30, 2)
        }
    
    def generate_trend_report(self) -> Dict:
        stock_df = self.inventory.get_current_stock()
        transactions_df = self.inventory.get_transactions_df()
        
        if stock_df.empty:
            return {}
        
        report = {
            'total_products': len(stock_df),
            'total_inventory_value': stock_df['total_value'].sum(),
            'low_stock_items': len(self.inventory.get_low_stock_items()),
            'top_value_products': stock_df.nlargest(5, 'total_value')[['name', 'total_value']].to_dict('records'),
            'category_breakdown': stock_df.groupby('category')['total_value'].sum().to_dict()
        }
        
        if not transactions_df.empty:
            recent_transactions = transactions_df[
                transactions_df['timestamp'] >= datetime.now() - timedelta(days=30)
            ]
            
            report['recent_activity'] = {
                'total_transactions': len(recent_transactions),
                'total_in': recent_transactions[recent_transactions['type'] == 'in']['quantity'].sum(),
                'total_out': recent_transactions[recent_transactions['type'] == 'out']['quantity'].sum(),
                'most_active_products': recent_transactions['product_name'].value_counts().head(5).to_dict()
            }
        
        return report

def create_sample_data(inventory: InventoryManager):
    products = [
        Product("P001", "Laptop Dell XPS", "Electronics", 1200.00, "Dell Corp", 5, 50),
        Product("P002", "Office Chair", "Furniture", 250.00, "Chair Co", 3, 30),
        Product("P003", "Printer Paper A4", "Stationery", 8.50, "Paper Inc", 20, 200),
        Product("P004", "Wireless Mouse", "Electronics", 35.00, "Tech Corp", 10, 100),
        Product("P005", "Desk Lamp", "Furniture", 75.00, "Light Co", 5, 50),
        Product("P006", "USB Cable", "Electronics", 15.00, "Cable Co", 15, 150),
        Product("P007", "Notebook", "Stationery", 3.50, "Paper Inc", 25, 250),
        Product("P008", "Monitor 24inch", "Electronics", 350.00, "Screen Co", 3, 30)
    ]
    
    for product in products:
        inventory.add_product(product)
    
    base_date = datetime.now() - timedelta(days=60)
    
    sample_transactions = [
        ("P001", "in", 20, 1200.00, 0),
        ("P002", "in", 15, 250.00, 2),
        ("P003", "in", 100, 8.50, 5),
        ("P004", "in", 50, 35.00, 7),
        ("P005", "in", 25, 75.00, 10),
        ("P006", "in", 80, 15.00, 12),
        ("P007", "in", 150, 3.50, 15),
        ("P008", "in", 12, 350.00, 18),
        
        ("P001", "out", 3, 0, 20),
        ("P002", "out", 2, 0, 22),
        ("P003", "out", 30, 0, 25),
        ("P004", "out", 15, 0, 28),
        ("P005", "out", 5, 0, 30),
        ("P006", "out", 25, 0, 32),
        ("P007", "out", 40, 0, 35),
        ("P008", "out", 2, 0, 38),
        
        ("P001", "out", 2, 0, 45),
        ("P003", "out", 20, 0, 47),
        ("P004", "out", 10, 0, 50),
        ("P006", "out", 15, 0, 52),
        ("P007", "out", 25, 0, 55),
    ]
    
    for product_id, txn_type, qty, price, days_ago in sample_transactions:
        txn_date = base_date + timedelta(days=days_ago)
        
        if txn_type == "in":
            inventory.stock_in(product_id, qty, price, f"Initial stock - {txn_date.date()}")
        else:
            inventory.stock_out(product_id, qty, f"Sale - {txn_date.date()}")
        
        inventory.transactions[-1].timestamp = txn_date

def create_visualizations(inventory: InventoryManager, analyzer: TrendAnalyzer):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    stock_df = inventory.get_current_stock()
    
    if not stock_df.empty:
        category_values = stock_df.groupby('category')['total_value'].sum()
        axes[0, 0].pie(category_values.values, labels=category_values.index, autopct='%1.1f%%')
        axes[0, 0].set_title('Inventory Value by Category')
        
        top_products = stock_df.nlargest(8, 'total_value')
        axes[0, 1].barh(top_products['name'], top_products['total_value'])
        axes[0, 1].set_title('Top Products by Value')
        axes[0, 1].set_xlabel('Total Value ($)')
    
    transactions_df = inventory.get_transactions_df()
    
    if not transactions_df.empty:
        daily_transactions = transactions_df.groupby(transactions_df['timestamp'].dt.date).size()
        axes[1, 0].plot(daily_transactions.index, daily_transactions.values, marker='o')
        axes[1, 0].set_title('Daily Transaction Count')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Transactions')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        stock_levels = stock_df[['name', 'current_stock', 'reorder_level']]
        x_pos = range(len(stock_levels))
        axes[1, 1].bar(x_pos, stock_levels['current_stock'], alpha=0.7, label='Current Stock')
        axes[1, 1].bar(x_pos, stock_levels['reorder_level'], alpha=0.7, label='Reorder Level')
        axes[1, 1].set_title('Stock Levels vs Reorder Points')
        axes[1, 1].set_xlabel('Products')
        axes[1, 1].set_ylabel('Quantity')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels([name[:10] for name in stock_levels['name']], rotation=45)
        axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('inventory_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("=== Inventory Management System with Trend Analysis ===\n")
    
    inventory = InventoryManager()
    analyzer = TrendAnalyzer(inventory)
    
    print("Creating sample data...")
    create_sample_data(inventory)
    
    print("\n1. Current Stock Overview:")
    stock_df = inventory.get_current_stock()
    print(stock_df.to_string(index=False))
    
    print(f"\nTotal Inventory Value: ${stock_df['total_value'].sum():,.2f}")
    
    print("\n2. Low Stock Alert:")
    low_stock = inventory.get_low_stock_items()
    if not low_stock.empty:
        print(low_stock[['name', 'current_stock', 'reorder_level']].to_string(index=False))
    else:
        print("No items need reordering.")
    
    print("\n3. Recent Transactions (Last 10):")
    transactions_df = inventory.get_transactions_df()
    if not transactions_df.empty:
        recent = transactions_df.tail(10)[['transaction_id', 'product_name', 'type', 'quantity', 'timestamp']]
        print(recent.to_string(index=False))
    
    print("\n4. Trend Analysis:")
    for product_id in ["P001", "P003", "P004"]:
        product_name = inventory.products[product_id].name
        turnover = analyzer.calculate_turnover_rate(product_id)
        forecast = analyzer.forecast_demand(product_id)
        
        print(f"\n{product_name} ({product_id}):")
        print(f"  Turnover Rate: {turnover:.2f}")
        print(f"  Daily Avg Demand: {forecast['daily_avg']}")
        print(f"  Monthly Forecast: {forecast['monthly_forecast']}")
    
    print("\n5. Overall Trend Report:")
    report = analyzer.generate_trend_report()
    print(f"Total Products: {report['total_products']}")
    print(f"Total Inventory Value: ${report['total_inventory_value']:,.2f}")
    print(f"Items Needing Reorder: {report['low_stock_items']}")
    
    if 'recent_activity' in report:
        activity = report['recent_activity']
        print(f"Recent Transactions (30 days): {activity['total_transactions']}")
        print(f"Total Stock In: {activity['total_in']}")
        print(f"Total Stock Out: {activity['total_out']}")
    
    print("\n6. Generating visualizations...")
    create_visualizations(inventory, analyzer)
    print("Dashboard saved as 'inventory_dashboard.png'")
    
    print("\nInventory management system demonstration completed!")

if __name__ == "__main__":
    main()