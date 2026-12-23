# Live Federated Learning: CLIENT 2

Client 2 of the live federated learning demo (sentiment + 16 capital categories).
Open it on any device (laptop or mobile phone), write your own messages, train locally, and
send **only the weight update** to the server. Your messages never leave this app.

Server: [fl-live-server](https://github.com/maryam469/fl-live-server). Other client:
[fl-client-1](https://github.com/maryam469/fl-client-1).

## Deploy on Streamlit Community Cloud
1. share.streamlit.io, then **Create app**, then **Deploy a public app from GitHub**.
2. Repository `maryam469/fl-client-2`, branch `main`, main file `streamlit_app.py`.
3. Advanced settings: Python 3.12. Secrets:
   ```
   FL_SERVER = "https://<your-server-app>.streamlit.app/api"
   # FL_TOKEN = "a-password"   (only if the server has one)
   ```
4. Deploy. (The server address can also be typed in the sidebar.)

## Demo steps
1. Download global weights. 2. Add your messages (sentiment + capital). 3. Train locally.
4. Send update to server. 5. After the server averages, download again and test the sentence.
