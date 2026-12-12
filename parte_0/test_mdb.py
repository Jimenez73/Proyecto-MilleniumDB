import millenniumdb_driver

# Conectamos al servidor local de Docker
url = 'ws://localhost:1234'
db_driver = millenniumdb_driver.driver(url)
session = db_driver.session()

# Hello World
query = """
MATCH (?n :Person)
RETURN COUNT(?n) AS ?total_personas
"""

print("Conectando con MillenniumDB...")

try:
    # Ejecutamos la consulta
    result = session.run(query)
    
    # Extraemos la información. result.data() devuelve una lista de diccionarios
    data = result.data()
    
    if data:
        cantidad = data[0]['total_personas']
        print(f"✅ ¡Conexión exitosa! Total de legisladores en la base de datos: {cantidad}")
    else:
        print("⚠️ La consulta se ejecutó, pero no devolvió resultados.")

except Exception as e:
    print(f"❌ Error durante la ejecución: {e}")

finally:
    # Cerrar la conexión para liberar recursos
    db_driver.close()