ui            = true
disable_mlock = true
api_addr      = "https://CHANGE_ME.duckdns.org"   # ton domaine public

storage "file" {
  path = "/vault/file"
}

# TLS est termine par Caddy ; ce listener n'est joignable que dans le reseau Docker
listener "tcp" {
  address     = "0.0.0.0:8200"
  tls_disable = true
}
