from fastapi import HTTPException, status


class AppHTTPException(HTTPException):
    def __init__(self, code: str, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        super().__init__(status_code=status_code, detail={"code": code, "message": message})


class ValidationErrorException(AppHTTPException):
    def __init__(self, message: str = "Validation failed"):
        super().__init__("validation_error", message, status.HTTP_422_UNPROCESSABLE_ENTITY)


class NotFoundException(AppHTTPException):
    def __init__(self, message: str = "Resource not found"):
        super().__init__("not_found", message, status.HTTP_404_NOT_FOUND)


class ProcessingException(AppHTTPException):
    def __init__(self, message: str = "Processing failed"):
        super().__init__("processing_error", message, status.HTTP_500_INTERNAL_SERVER_ERROR)


class ServiceUnavailableException(AppHTTPException):
    def __init__(self, message: str = "Service temporarily unavailable"):
        super().__init__("service_unavailable", message, status.HTTP_503_SERVICE_UNAVAILABLE)
