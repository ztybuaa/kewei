from requests.cookies import RequestsCookieJar


# Public release uses an empty cookie jar. If a deployment needs cookies for a
# specific site, load them from a local ignored file or environment variable.
COOKIES = RequestsCookieJar()
