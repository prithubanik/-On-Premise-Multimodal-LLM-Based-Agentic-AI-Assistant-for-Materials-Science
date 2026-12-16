import socket
import threading

def pipe(src, dst):
    while True:
        try:
            data = src.recv(4096)
            if not data: break
            dst.sendall(data)
        except:
            break

def handle(client):
    try:
        # CONNECTS DIRECTLY TO YOUR GEMMA_CHATBOT CONTAINER
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.connect(('gemma_chatbot', 8501)) 
        threading.Thread(target=pipe, args=(client, server), daemon=True).start()
        threading.Thread(target=pipe, args=(server, client), daemon=True).start()
    except Exception as e:
        print(f"Connection failed: {e}")
        client.close()

def main():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('0.0.0.0', 8905)) 
    s.listen(100)
    print("🚀 Network Bridge Container Active on port 8905!")
    
    while True:
        try:
            client, addr = s.accept()
            threading.Thread(target=handle, args=(client,), daemon=True).start()
        except KeyboardInterrupt:
            break
        except:
            pass

if __name__ == '__main__':
    main()