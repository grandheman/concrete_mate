# Skill: Database Integration for AI Agents

Connect AI agents to relational databases using raw SQL, SQLAlchemy ORM, and in-memory databases for testing.

## When to Use
- User wants an agent that can query or modify a database
- User needs SQLAlchemy ORM integration for an agent
- User asks about storing/retrieving structured data in an agent system
- User wants to set up database-backed tools for agents
- User needs in-memory SQLite for testing

## Instructions

### 1. SQLite Direct Access (Quick Start)

```python
import sqlite3
from pathlib import Path


class DatabaseTool:
    """Simple SQLite database tool for agents."""

    def __init__(self, db_path: str = "agent_data.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def query(self, sql: str, params: tuple = ()) -> dict:
        """Execute a read-only query."""
        if not sql.strip().upper().startswith("SELECT"):
            return {"error": "Only SELECT queries allowed via this tool"}
        try:
            cursor = self.conn.execute(sql, params)
            rows = [dict(row) for row in cursor.fetchall()]
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return {"columns": columns, "rows": rows, "count": len(rows)}
        except sqlite3.Error as e:
            return {"error": str(e)}

    def execute(self, sql: str, params: tuple = ()) -> dict:
        """Execute a write operation (INSERT, UPDATE, DELETE)."""
        try:
            cursor = self.conn.execute(sql, params)
            self.conn.commit()
            return {"rows_affected": cursor.rowcount, "last_id": cursor.lastrowid}
        except sqlite3.Error as e:
            self.conn.rollback()
            return {"error": str(e)}

    def get_schema(self) -> dict:
        """Return the database schema for agent context."""
        tables = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        schema = {}
        for table in tables:
            name = table["name"]
            cols = self.conn.execute(f"PRAGMA table_info({name})").fetchall()
            schema[name] = [
                {"name": c["name"], "type": c["type"], "nullable": not c["notnull"]}
                for c in cols
            ]
        return schema

    def close(self):
        self.conn.close()
```

### 2. SQLAlchemy ORM Integration

```python
from datetime import datetime

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


# Define Models
class Customer(Base):
    __tablename__ = "customers"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(200), unique=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    orders = relationship("Order", back_populates="customer")


class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True)
    name = Column(String(200), nullable=False)
    price = Column(Float, nullable=False)
    description = Column(Text)
    stock = Column(Integer, default=0)


class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    quantity = Column(Integer, nullable=False)
    total = Column(Float, nullable=False)
    status = Column(String(50), default="pending")
    created_at = Column(DateTime, default=datetime.utcnow)
    customer = relationship("Customer", back_populates="orders")
    product = relationship("Product")


# Database Manager
class DatabaseManager:
    """SQLAlchemy-based database manager for AI agents."""

    def __init__(self, db_url: str = "sqlite:///agent_data.db"):
        self.engine = create_engine(db_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        Base.metadata.create_all(self.engine)

    def get_session(self) -> Session:
        return self.SessionLocal()

    # CRUD operations as agent tools

    def search_customers(self, query: str) -> dict:
        """Search customers by name or email."""
        with self.get_session() as session:
            results = session.query(Customer).filter(
                (Customer.name.ilike(f"%{query}%")) |
                (Customer.email.ilike(f"%{query}%"))
            ).all()
            return {
                "customers": [
                    {"id": c.id, "name": c.name, "email": c.email}
                    for c in results
                ]
            }

    def get_order_history(self, customer_id: int) -> dict:
        """Get order history for a customer."""
        with self.get_session() as session:
            orders = session.query(Order).filter(
                Order.customer_id == customer_id
            ).all()
            return {
                "orders": [
                    {
                        "id": o.id,
                        "product": o.product.name,
                        "quantity": o.quantity,
                        "total": o.total,
                        "status": o.status,
                        "date": o.created_at.isoformat(),
                    }
                    for o in orders
                ]
            }

    def check_inventory(self, product_name: str) -> dict:
        """Check stock for a product."""
        with self.get_session() as session:
            products = session.query(Product).filter(
                Product.name.ilike(f"%{product_name}%")
            ).all()
            return {
                "products": [
                    {"id": p.id, "name": p.name, "price": p.price, "stock": p.stock}
                    for p in products
                ]
            }

    def create_order(self, customer_id: int, product_id: int, quantity: int) -> dict:
        """Create a new order."""
        with self.get_session() as session:
            product = session.query(Product).get(product_id)
            if not product:
                return {"error": "Product not found"}
            if product.stock < quantity:
                return {"error": f"Insufficient stock. Available: {product.stock}"}

            order = Order(
                customer_id=customer_id,
                product_id=product_id,
                quantity=quantity,
                total=product.price * quantity,
            )
            product.stock -= quantity
            session.add(order)
            session.commit()
            return {"order_id": order.id, "total": order.total, "status": order.status}

    def get_schema_description(self) -> str:
        """Get a natural language description of the schema for the LLM."""
        return (
            "Database schema:\n"
            "- customers (id, name, email, created_at)\n"
            "- products (id, name, price, description, stock)\n"
            "- orders (id, customer_id, product_id, quantity, total, status, created_at)\n"
            "Relationships: customers have many orders; orders belong to a customer and a product."
        )
```

### 3. Registering Database Tools with an Agent

```python
def register_db_tools(agent, db: DatabaseManager):
    """Register database operations as agent tools."""

    agent.register_tool(
        tool_fn=db.search_customers,
        name="search_customers",
        description="Search for customers by name or email address.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Name or email to search for"}
            },
            "required": ["query"],
        },
    )

    agent.register_tool(
        tool_fn=db.get_order_history,
        name="get_order_history",
        description="Get the order history for a specific customer.",
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "Customer ID"}
            },
            "required": ["customer_id"],
        },
    )

    agent.register_tool(
        tool_fn=db.check_inventory,
        name="check_inventory",
        description="Check product inventory/stock levels by product name.",
        parameters={
            "type": "object",
            "properties": {
                "product_name": {"type": "string", "description": "Product name to search"}
            },
            "required": ["product_name"],
        },
    )

    agent.register_tool(
        tool_fn=db.create_order,
        name="create_order",
        description="Create a new order for a customer. Checks stock availability.",
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "Customer ID"},
                "product_id": {"type": "integer", "description": "Product ID"},
                "quantity": {"type": "integer", "description": "Number of units", "minimum": 1},
            },
            "required": ["customer_id", "product_id", "quantity"],
        },
    )
```

### 4. In-Memory Database for Testing

```python
import pytest


@pytest.fixture
def test_db():
    """Create an in-memory database for tests."""
    db = DatabaseManager(db_url="sqlite:///:memory:")

    # Seed test data
    with db.get_session() as session:
        customer = Customer(name="Jane Doe", email="jane@example.com")
        product = Product(name="Widget", price=9.99, stock=100)
        session.add_all([customer, product])
        session.commit()

    yield db


def test_search_customers(test_db):
    result = test_db.search_customers("Jane")
    assert len(result["customers"]) == 1
    assert result["customers"][0]["name"] == "Jane Doe"


def test_create_order_insufficient_stock(test_db):
    result = test_db.create_order(customer_id=1, product_id=1, quantity=9999)
    assert "error" in result
    assert "Insufficient stock" in result["error"]
```

### 5. PostgreSQL / MySQL Connection

```python
# PostgreSQL
db = DatabaseManager(db_url="postgresql://user:password@localhost:5432/agent_db")

# MySQL
db = DatabaseManager(db_url="mysql+pymysql://user:password@localhost:3306/agent_db")

# Connection pooling for production
from sqlalchemy import create_engine

engine = create_engine(
    "postgresql://user:password@localhost:5432/agent_db",
    pool_size=10,
    max_overflow=20,
    pool_timeout=30,
    pool_recycle=1800,
)
```

### Best Practices

- **Use parameterized queries**: Never interpolate user input into SQL strings (prevents SQL injection).
- **ORM over raw SQL**: SQLAlchemy maps tables to Python classes, reducing boilerplate and injection risk.
- **Read-only by default**: Agent query tools should only allow SELECT unless explicitly authorized.
- **In-memory for tests**: Use `sqlite:///:memory:` for fast, isolated test databases.
- **Connection pooling**: Use SQLAlchemy's built-in pool for production database connections.
- **Schema as context**: Pass the database schema description to the LLM's system prompt so it knows what tables/columns exist.
- **Transaction safety**: Use `session.commit()` / `session.rollback()` in try/except blocks.
